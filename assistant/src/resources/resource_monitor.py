"""Low-priority, engine-neutral resource telemetry. No inference or policy gates.

Producers enqueue small observations; one consumer owns all statistical updates.
Missing engine metrics are not zero. No prompts, tool arguments or output are saved.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache, wraps
import json
import logging
import math
import os
import platform
import queue
import re
import statistics
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ACTIVE_SAMPLE_SECONDS = 2
IDLE_SAMPLE_SECONDS = 8
ENGINE_POLL_SECONDS = 8
PROBE_TIMEOUT_SECONDS = 2
FLUSH_SECONDS = 30
SHUTDOWN_TIMEOUT_SECONDS = 8
QUEUE_SIZE = 4096
DRAIN_BATCH = 256
WINDOW = 32
WARM_SAMPLES = 5
ESTIMATOR_VERSION = 2
MAD_SCALE = 1.4826
MIN_DELIVERY_SECONDS = 0.25
MIN_DELIVERY_EVENTS = 3
# Discard bursts as decode proxies, not a hardware-specific speed limit.
MIN_DELIVERY_ACTIVE_FRACTION = 0.5
EWMA_ALPHA = 0.20
OUTLIER_SIGMAS = 3.0
OUTLIER_FLOOR_FRACTION = 0.25
REGIME_CONFIRM = 3
REGIME_ALPHA = 0.50
ACTIVE_SPAN_TTL_SECONDS = 7200
SLOWDOWN_RATIO = 0.80
MAX_SERIES = 512
MAX_PROFILES = 64
MAX_CONFIGURATIONS_PER_MODEL = 12
MAX_PROFILE_BYTES = 8_000_000
REPORT_SERIES = 24
REPORT_FAMILY_PREFIXES = ("model.", "inference.", "tool.parallel_reads.", "swarm.", "worker.",
                          "web.", "memory.", "tool.", "task.", "cpu.", "hardware.")
REPORT_PRIORITY_METRICS = ("model.load_s", "model.acquire_s", "inference.elapsed_s", "inference.ttft_s", "inference.decode_tps",
                           "inference.prefill_tps", "inference.delivery_tps", "inference.end_to_end_tps",
                           "tool.parallel_reads.wall_s", "tool.parallel_reads.cumulative_s", "tool.parallel_reads.peak",
                           "tool.parallel_reads.overlap_s", "web.pack_s", "web.pack_skipped_s")
POLL_QUEUE_SECONDS = 0.10
MAX_PAYLOAD_CLASSIFY_CHARS = 100_000
CONFIDENT_CV = 0.25
MIN_VARIANCE_SCALE = 1e-6
P90_QUANTILE = 0.90
CONTEXT_BUCKETS = (8192, 32768, 65536, 131072, 262144, 524288, 1048576)
METRIC_NAME = re.compile(r"^[a-zA-Z0-9_.:-]{1,100}$")
log = logging.getLogger(__name__)
observation_identity = ContextVar("resource_observation_identity", default=None)


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:20]


def context_bucket(tokens):
    if not number(tokens):
        return "unknown"
    return str(next((limit for limit in CONTEXT_BUCKETS if tokens <= limit), "larger"))


def report_family(key):
    return next((prefix for prefix in REPORT_FAMILY_PREFIXES if key.startswith(prefix)), "other")


def select_report_series(series, limit=REPORT_SERIES):
    """Reserve coverage by family and distinct metrics before duplicate buckets."""
    families = {}
    for key in sorted(series, key=lambda k: (
            "|ok|" not in k,
            REPORT_PRIORITY_METRICS.index(k.split("|")[0]) if k.split("|")[0] in REPORT_PRIORITY_METRICS else len(REPORT_PRIORITY_METRICS),
            -series[k].get("n", 0), k)):
        families.setdefault(report_family(key), {}).setdefault(key.split("|")[0], []).append(key)
    queues = []
    for family in (*REPORT_FAMILY_PREFIXES, "other"):
        metrics = families.get(family, {})
        queue = []
        while any(metrics.values()):
            for keys in metrics.values():
                if keys:
                    queue.append(keys.pop(0))
        if queue:
            queues.append(deque(queue))
    chosen = []
    while len(chosen) < limit and any(queues):
        for q in queues:
            if q and len(chosen) < limit:
                chosen.append(q.popleft())
    return chosen


def profile_path(root, model):
    # Human-readable name plus stable suffix only to avoid collisions/path traversal.
    name = re.sub(r"[^\w .-]", "_", model).strip(" .")[:100] or "model"
    return root / f"{name}-{fingerprint(model)}.json"


class Estimate:
    """EWMA with clipped innovations, raw tail quantiles and regime adaptation.

    A single latency spike is recorded but cannot dominate prediction. Three
    consecutive same-direction outliers increase adaptation rate, so a sustained
    change is not permanently treated as noise. Warmup uses a median and median absolute deviation.
    Failed/cancelled observations belong in separate series.
    """
    def __init__(self, state=None):
        state = state or {}
        self.n = int(state.get("n", 0))
        self.mean = float(state.get("mean", 0))
        self.var = float(state.get("var", 0))
        self.low = state.get("low")
        self.high = state.get("high")
        self.tail = deque(state.get("tail", []), maxlen=WINDOW)
        self.direction = int(state.get("direction", 0))
        self.streak = int(state.get("streak", 0))
        self.regime_bound = state.get("regime_bound")

    def add(self, value):
        if not number(value):
            return
        value = float(value)
        self.low = value if self.low is None else min(self.low, value)
        self.high = value if self.high is None else max(self.high, value)
        self.tail.append(value)
        self.n += 1
        if self.n <= WARM_SAMPLES:
            self.mean = statistics.median(self.tail)
            mad = statistics.median(abs(x-self.mean) for x in self.tail)
            self.var = (MAD_SCALE * mad) ** 2
            return
        alpha = EWMA_ALPHA
        delta = value - self.mean
        bound = max(OUTLIER_SIGMAS * math.sqrt(max(0, self.var)),
                    OUTLIER_FLOOR_FRACTION * self.mean, MIN_VARIANCE_SCALE)
        # During a candidate regime, do not let the clipped innovations raise
        # the threshold enough to mask subsequent similar deviations.
        if self.streak and self.regime_bound is not None:
            bound = min(bound, self.regime_bound)
        direction = 1 if delta > bound else -1 if delta < -bound else 0
        if direction and direction == self.direction:
            self.streak += 1
        else:
            self.streak = int(bool(direction))
            self.regime_bound = bound if direction else None
        self.direction = direction
        if self.streak >= REGIME_CONFIRM:
            alpha = REGIME_ALPHA
        else:
            delta = max(-bound, min(bound, delta))
        self.mean += alpha * delta
        self.var = (1 - alpha) * (self.var + alpha * delta * delta)

    def state(self):
        return dict(n=self.n, mean=self.mean, var=self.var, low=self.low,
                    high=self.high, tail=list(self.tail), direction=self.direction,
                    streak=self.streak, regime_bound=self.regime_bound,
                    estimator_version=ESTIMATOR_VERSION)

    def summary(self):
        values = sorted(self.tail)
        p90 = values[max(0, math.ceil(P90_QUANTILE * len(values)) - 1)] if values else None
        cv = math.sqrt(max(self.var, 0)) / max(self.mean, MIN_VARIANCE_SCALE)
        confidence = "low" if self.n < WARM_SAMPLES or self.streak or cv > CONFIDENT_CV else (
            "high" if self.n >= WINDOW and cv <= CONFIDENT_CV else "medium")
        return dict(samples=self.n, estimate=round(self.mean, 4),
                    median=round(statistics.median(values), 4) if values else None,
                    p90=round(p90, 4) if p90 is not None else None,
                    min=self.low, max=self.high, confidence=confidence)


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".profile-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def default_root():
    return Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state") / "personal-assistant" / "resource_profiles"


def config_identity(router, alias):
    """Hash accessible configuration and hardware facts, not huge model files."""
    profile = getattr(router, "profiles", {}).get(alias, getattr(router, "models_preset", None))
    try:
        p = Path(profile)
        config = hashlib.sha256(p.read_bytes()).hexdigest() if p.stat().st_size <= MAX_PROFILE_BYTES else str(p.stat().st_mtime_ns)
    except (OSError, TypeError, ValueError):
        config = None
    return fingerprint({"engine": getattr(router, "name", "unknown"),
                        "config": config, "alias": alias,
                        "hardware": hardware_identity(),
                        "devices": os.getenv(str(getattr(router, "name", "")).upper() + "_CUDA_VISIBLE_DEVICES"),
                        "root": str(getattr(router, "root", ""))})


@lru_cache(maxsize=1)
def hardware_identity():
    # Stable within a workstation, no prompt or user data.
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
        ram = Path("/proc/meminfo").read_text().splitlines()[0]
    except (OSError, StopIteration, IndexError):
        cpu, ram = platform.machine(), None
    gpus = []
    for path in sorted(Path("/proc/driver/nvidia/gpus").glob("*/information")):
        try:
            gpus.append([line for line in path.read_text().splitlines() if line.startswith(("Model:", "Bus Location:"))])
        except OSError:
            pass
    return [cpu, ram, os.cpu_count(), gpus]


class HardwareSampler:
    def __init__(self):
        self.previous_cpu = None

    def sample(self):
        result = {}
        try:
            fields = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
            total, idle = sum(fields), sum(fields[3:5])
            if self.previous_cpu:
                dt, di = total - self.previous_cpu[0], idle - self.previous_cpu[1]
                if dt > 0:
                    result["cpu_pct"] = round(max(0, min(100, 100 * (dt - di) / dt)), 2)
            self.previous_cpu = total, idle
            mem = {row.split(":")[0]: int(row.split()[1]) for row in Path("/proc/meminfo").read_text().splitlines()
                   if len(row.split()) >= 2}
            result["ram_total_mib"] = round(mem["MemTotal"] / 1024, 2)
            result["ram_available_mib"] = round(mem["MemAvailable"] / 1024, 2)
        except (OSError, ValueError, KeyError, IndexError):
            pass
        try:
            command = ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                       "--format=csv,noheader,nounits"]
            output = subprocess.run(command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_SECONDS, check=True)
            GPUs = []
            for line in output.stdout.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) != 7:
                    continue
                row = {"index": parts[0], "name": parts[1]}
                for key, val in zip(("utilization_pct", "vram_used_mib", "vram_total_mib", "temperature_c", "power_w"), parts[2:]):
                    try:
                        if number(float(val)):
                            row[key] = float(val)
                    except ValueError:
                        pass
                GPUs.append(row)
            result["gpus"] = GPUs
        except (OSError, subprocess.SubprocessError):
            pass
        return result


class ResourceMonitor:
    def __init__(self, root=None, sampler=None):
        self.root = Path(root) if root is not None else default_root()
        self.sampler = sampler or HardwareSampler()
        self.events = queue.Queue(maxsize=QUEUE_SIZE)
        # Only physical inference lifecycle events use this low-volume reliable
        # lane so dropping a timing sample cannot leak concurrency reservations.
        self.lifecycle = queue.SimpleQueue()
        self.stop_event = threading.Event()
        self.lock = threading.RLock()
        self.thread = None
        self.router = None
        self.profiles = {}
        self.dirty = set()
        self.active = {}
        self.current = None
        self.hardware = {}
        self.dropped = 0
        self._identity_cache = {}
        self.last_probe = None

    def start(self, router=None):
        if self.thread and self.thread.is_alive():
            return
        self.router = router
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(SHUTDOWN_TIMEOUT_SECONDS)
            if self.thread.is_alive():
                log.warning("Resource monitor did not stop within shutdown timeout")

    def identity(self, alias=None, router=None, *, cpu=False, configuration=None):
        if cpu:
            return (alias or "unknown", "cpu", fingerprint([configuration, hardware_identity()]))
        router = router or self.router
        if not alias:
            explicit = observation_identity.get()
            if explicit:
                return explicit
            with self.lock:
                if self.current and self.last_probe and time.time()-self.last_probe <= ENGINE_POLL_SECONDS*2:
                    return self.current
                return ("unknown", getattr(router, "name", "unknown"), "unknown")
        # For engines whose transport model differs from catalog alias, retain
        # the actual engine model name when the selected profile is resident.
        name = getattr(router, "model_id", None) if getattr(router, "active", None) == alias else None
        name = name if isinstance(name, str) and name else alias
        engine = getattr(router, "name", "unknown")
        # Config file hash is computed once per active profile until a load event
        # invalidates it. No filesystem or network calls at every token/event.
        key = (id(router), alias)
        config = self._identity_cache.get(key)
        if config is None:
            config = config_identity(router, alias)
            self._identity_cache[key] = config
        return (name, engine, config)

    def invalidate(self, router, alias):
        self._identity_cache.pop((id(router), alias), None)

    def enqueue(self, event):
        if self.stop_event.is_set():
            return
        if event[0] in {"start", "end", "loaded"}:
            self.lifecycle.put(event)
            return
        try:
            self.events.put_nowait(event)
        except queue.Full:
            self.dropped += 1

    def report(self, metric, value, *, identity=None, outcome="ok", group="all"):
        if not isinstance(metric, str) or not METRIC_NAME.fullmatch(metric) or not number(value):
            return
        self.enqueue(("report", identity or self.identity(), metric, float(value), outcome, group))

    @contextmanager
    def measure(self, metric, *, identity=None, group="all"):
        ident = identity or self.identity()
        started, outcome = time.monotonic(), "ok"
        try:
            yield
        except BaseException:
            outcome = "failed"
            raise
        finally:
            self.report(metric, time.monotonic() - started, identity=ident, outcome=outcome, group=group)

    def begin_inference(self, identity, role, *, device="gpu"):
        span = InferenceSpan(self, identity, role, device)
        self.enqueue(("start", span.id, identity, device))
        return span

    def _profile(self, identity):
        model, engine, config = identity
        if model not in self.profiles:
            if len(self.profiles) >= MAX_PROFILES:
                raise ValueError("Profile limit reached")
            data = {}
            path = profile_path(self.root, model)
            try:
                if path.stat().st_size <= MAX_PROFILE_BYTES:
                    data = json.loads(path.read_text())
                if data.get("model_name") != model:
                    data = {}
            except (OSError, ValueError, AttributeError):
                pass
            self.profiles[model] = {"model_name": model, "configurations": data.get("configurations", {})}
            for conf in self.profiles[model]["configurations"].values():
                series = conf.get("series", {})
                for key, old in list(series.items()):
                    if old.get("estimator_version") == ESTIMATOR_VERSION:
                        continue
                    if key.startswith(("inference.delivery_tps|", "web.pack_s|")):
                        # Old burst-derived rates and no-op-inclusive web pack
                        # measures are not comparable with the corrected series.
                        del series[key]
                    else:
                        rebuilt = Estimate()
                        for value in old.get("tail", []):
                            rebuilt.add(value)
                        series[key] = rebuilt.state()
                    self.dirty.add(model)
        profile = self.profiles[model]
        configurations = profile["configurations"]
        if config not in configurations and len(configurations) >= MAX_CONFIGURATIONS_PER_MODEL:
            oldest = min(configurations, key=lambda key: configurations[key].get("updated_at", 0))
            configurations.pop(oldest)
        return configurations.setdefault(config, {"engine": engine, "series": {}})

    def _update(self, ident, metric, value, outcome, group):
        if not number(value):
            return
        if ident[0] == "unknown":
            return
        config = self._profile(ident)
        series = config["series"]
        key = f"{metric}|{outcome}|{group}"
        if key not in series and len(series) >= MAX_SERIES:
            return
        stat = Estimate(series.get(key))
        stat.add(value)
        series[key] = stat.state()
        config["updated_at"] = time.time()
        self.dirty.add(ident[0])

    def process(self, event):
        with self.lock:
            typ = event[0]
            if typ == "report":
                self._update(*event[1:])
            elif typ == "loaded":
                self.current, self.last_probe = event[1], time.time()
                self._profile(self.current)
            elif typ == "start":
                _, ident, identity, device = event
                self.active[ident] = {"identity": identity, "device": device, "peak": 1, "started": time.monotonic()}
                peers = [row for row in self.active.values() if row["device"] == device]
                for row in peers:
                    row["peak"] = max(row["peak"], len(peers))
            elif typ == "end":
                _, span = event
                row = self.active.pop(span["id"], None)
                # Lost start events must not invent a concurrency measurement.
                peak = row["peak"] if row else "unknown"
                group = f"{span['role']}:peak={peak}:ctx={context_bucket(span.get('prompt_tokens'))}"
                ident, outcome = span["identity"], span["outcome"]
                for name in ("elapsed_s", "ttft_s", "prompt_tokens", "completion_tokens", "cached_tokens",
                             "decode_tps", "delivery_tps", "end_to_end_tps", "prefill_tps", "engine_prompt_s", "engine_decode_s"):
                    self._update(ident, "inference." + name, span.get(name), outcome, group)
                self._update(ident, "inference.elapsed_s", span.get("elapsed_s"), outcome, f"{span['role']}:peak={peak}")

    def drain(self):
        for source in (self.lifecycle, self.events):
            for _ in range(DRAIN_BATCH):
                try:
                    event = source.get_nowait()
                except queue.Empty:
                    break
                try:
                    self.process(event)
                except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
                    log.warning("Ignoring invalid resource observation", exc_info=True)

    def _probe(self):
        """Inspect only running services; never call a router method that starts one."""
        router = self.router
        if router is None:
            return
        try:
            process = getattr(router, "process", None)
            active = getattr(router, "active", None)
            if not router.running():
                ident = None
            else:
                import requests
                with requests.Session() as session:
                    session.trust_env = False
                    engine = getattr(router, "name", "")
                    endpoint = "/health" if engine == "strata" else "/v1/models" if engine == "basalt" else "/models"
                    response = session.get(router.url + endpoint, timeout=PROBE_TIMEOUT_SECONDS)
                    response.raise_for_status()
                    body = response.json()
                if engine == "strata":
                    alias = getattr(router, "active", None)
                    ident = self.identity(alias, router) if alias and body.get("loaded") and body.get("model") == getattr(router, "model_id", None) else None
                else:
                    rows = body.get("data", body) if isinstance(body, dict) else body
                    loaded = []
                    for row in rows:
                        status = row.get("status")
                        if isinstance(status, dict):
                            status = status.get("value")
                        if status == "loaded" and isinstance(row.get("id"), str):
                            loaded.append(row["id"])
                    ident = self.identity(loaded[0], router) if len(loaded) == 1 else None
            if process is not getattr(router, "process", None) or active != getattr(router, "active", None):
                return
            with self.lock:
                self.current, self.last_probe = ident, time.time()
                if ident:
                    self._profile(ident)
        except Exception:
            # Last known identity can still serve diagnostics, but not as fresh.
            return

    def flush(self):
        with self.lock:
            # Only the monitor mutates profiles, so serialize outside the lock
            # after taking a short snapshot. Tool calls never wait for disk I/O.
            pending = [(model, self.profiles[model]) for model in self.dirty]
        for model, profile in pending:
            try:
                atomic_write(profile_path(self.root, model), profile)
                with self.lock:
                    self.dirty.discard(model)
            except (OSError, ValueError):
                log.warning("Resource profile persistence failed", exc_info=True)

    def _run(self):
        sample_at = probe_at = flush_at = 0
        while not self.stop_event.is_set():
            self.drain()
            now = time.monotonic()
            if now >= sample_at:
                try:
                    hardware = self.sampler.sample()
                    with self.lock:
                        self.hardware = {**hardware, "sampled_at": time.time()}
                        self.active = {k:v for k,v in self.active.items() if now-v["started"] < ACTIVE_SPAN_TTL_SECONDS}
                        if self.current and self.last_probe and time.time()-self.last_probe <= ENGINE_POLL_SECONDS*2:
                            gpu = sum(r["device"] == "gpu" for r in self.active.values())
                            cpu = sum(r["device"] == "cpu" for r in self.active.values())
                            group = f"gpu={gpu}:cpu={cpu}"
                            for key in ("cpu_pct", "ram_available_mib", "ram_total_mib"):
                                self._update(self.current, "hardware."+key, hardware.get(key), "ok", group)
                            for row in hardware.get("gpus", []):
                                for key in ("utilization_pct", "vram_used_mib", "temperature_c", "power_w"):
                                    self._update(self.current, f"hardware.gpu{row['index']}."+key, row.get(key), "ok", group)
                except Exception:
                    log.debug("Hardware sampling unavailable", exc_info=True)
                sample_at = now + (ACTIVE_SAMPLE_SECONDS if self.active else IDLE_SAMPLE_SECONDS)
            if now >= probe_at:
                self._probe()
                probe_at = now + ENGINE_POLL_SECONDS
            if now >= flush_at:
                self.flush()
                flush_at = now + FLUSH_SECONDS
            self.stop_event.wait(POLL_QUEUE_SECONDS)
        while not self.events.empty() or not self.lifecycle.empty():
            self.drain()
        self.flush()

    def status(self, scope="all"):
        if scope not in {"all", "hardware", "inference", "swarm", "background", "tools"}:
            return {"error": "invalid_scope"}
        with self.lock:
            ident = self.current
            hardware = dict(self.hardware)
            stale = self.last_probe is None or time.time() - self.last_probe > ENGINE_POLL_SECONDS * 2
            series = {}
            if ident and ident[0] in self.profiles:
                series = self.profiles[ident[0]]["configurations"].get(ident[2], {}).get("series", {})
            prefix = {"hardware": ("hardware.",), "inference": ("inference.", "model."), "swarm": ("worker.", "swarm.", "inference."),
                      "tools": ("tool.", "web.", "memory."), "background": ("cpu.",)}.get(scope)
            available = {k: v for k, v in series.items() if prefix is None or k.startswith(prefix)}
            if scope == "swarm":
                available = {k: v for k, v in available.items() if
                             not k.startswith("inference.") or "|main:peak=1" not in k}
            if scope in {"all", "background"}:
                for model, profile in self.profiles.items():
                    for config, cfg in profile["configurations"].items():
                        if cfg.get("engine") == "cpu":
                            for k, stat in cfg["series"].items():
                                available[f"cpu.{model}:{config}:{k}"] = stat
            selected = {k: Estimate(available[k]).summary() for k in select_report_series(available)}
            omitted = {}
            for k in available.keys() - selected.keys():
                family = report_family(k)
                omitted[family] = omitted.get(family, 0) + 1
            present_metrics = {k.split("|")[0] for k in available}
            returned_metrics = {k.split("|")[0] for k in selected}
            important = [m for m in REPORT_PRIORITY_METRICS if prefix is None or m.startswith(prefix)]
            # Report measured costs, not an uncalibrated numerical recommendation.
            # Compare only matching context buckets and role at different peaks.
            rates = {}
            for key, stat in series.items():
                if key.startswith("inference.decode_tps|ok|main:peak=") or key.startswith("inference.delivery_tps|ok|main:peak="):
                    parts = key.split(":")
                    if len(parts) == 3 and parts[2] != "ctx=unknown" and stat.get("n", 0) >= WARM_SAMPLES:
                        rates[(parts[0].split("|")[0], parts[1], parts[2])] = Estimate(stat).summary()
            comparisons = []
            for (metric, peak, bucket), value in rates.items():
                solo = rates.get((metric, "peak=1", bucket))
                if peak != "peak=1" and solo and solo["estimate"] > 0 and "low" not in (solo["confidence"], value["confidence"]):
                    comparisons.append({"metric": metric, "concurrency": peak, "context": bucket,
                                        "per_session_ratio": round(value["estimate"] / solo["estimate"], 3)})
            advice = ("Concurrent inference has shown lower per-session throughput in comparable contexts; "
                      "consider solo work unless useful overlap/delegation justifies cost."
                      if any(x["per_session_ratio"] < SLOWDOWN_RATIO for x in comparisons)
                      else "No sufficiently comparable slowdown evidence; choose based on dependencies and available capacity.")
            return {"model": ident[0] if ident else None, "engine": ident[1] if ident else None,
                    "configuration": ident[2] if ident else None, "model_status_stale": stale,
                    "model_status_checked_at": self.last_probe,
                    "hardware": hardware if scope in {"all", "hardware", "swarm", "background"} else {},
                    "active_inferences": len(self.active), "dropped_events": self.dropped,
                    "measurements": selected, "comparisons": comparisons[:REPORT_SERIES],
                    "coverage": {"available_series": len(available), "returned_series": len(selected),
                                 "omitted_by_family": omitted,
                                 "unavailable_priority_metrics": [m for m in important if m not in present_metrics],
                                 "omitted_priority_metrics": [m for m in important if m in present_metrics and m not in returned_metrics]},
                    "metric_semantics": {"delivery_tps": "completion tokens / whole request duration; only when streaming coverage is adequate; not native decoding",
                                         "end_to_end_tps": "completion tokens / whole request duration",
                                         "decode_tps": "native engine timing only",
                                         "model.acquire_s": "turn preparation acquisition including any wait for residency; not necessarily cold load",
                                         "prefill_tps": "native engine timing only",
                                         "cached_tokens": "engine-reported count; zero may mean unimplemented reporting; does not prove a cache miss"},
                    "advisory": advice, "advisory_only": True,
                    "remark": "Observed estimates are advisory, not restrictions. Unknown metrics are omitted; peak concurrency is not constant concurrency."}


class InferenceSpan:
    def __init__(self, monitor, identity, role, device):
        self.monitor, self.identity, self.role = monitor, identity, role
        self.id = uuid.uuid4().hex
        self.start = time.monotonic()
        self.first = self.last = None
        self.content_events = 0
        self.usage = {}
        self.timings = {}
        self.finished = False

    def observe(self, event):
        usage = event.get("usage")
        if isinstance(usage, dict):
            self.usage.update(usage)
        if isinstance(event.get("timings"), dict):
            self.timings.update(event["timings"])
        # Only real generated content, reasoning or structured calls count as TTFT.
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or choice.get("message") or {}
            if isinstance(delta, dict) and any(delta.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")):
                self.last = time.monotonic()
                self.content_events += 1
                if self.first is None:
                    self.first = self.last

    def end(self, outcome="ok"):
        if self.finished:
            return
        self.finished = True
        now = time.monotonic()
        prompt = self.usage.get("prompt_tokens")
        completion = self.usage.get("completion_tokens")
        details = self.usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        # Explicit native timing fields only. TTFT is not pure prefill.
        t = self.timings
        prompt_ms, decode_ms = t.get("prompt_ms"), t.get("predicted_ms")
        prompt_n, predicted_n = t.get("prompt_n"), t.get("predicted_n")
        if not number(cached) or (number(prompt) and cached > prompt):
            cached = None
        ttft = self.first - self.start if self.first is not None else None
        # Delivery includes waiting for buffered chunks/usage trailers. If
        # most of the post-first-token interval was not observed streaming,
        # abstain rather than train on an apparent instantaneous token burst.
        delivery = None
        after_first = now - self.first if self.first is not None else 0
        if (number(completion) and completion > 1 and self.content_events >= MIN_DELIVERY_EVENTS
                and self.first is not None and self.last is not None
                and self.last-self.first >= MIN_DELIVERY_SECONDS
                and after_first > 0 and self.last-self.first >= MIN_DELIVERY_ACTIVE_FRACTION*after_first):
            # Include TTFT in the wall-time delivery denominator: first delta
            # may already contain many generated tokens (buffered transport).
            delivery = completion / (now-self.start) if now > self.start else None
        vals = dict(id=self.id, identity=self.identity, role=self.role, outcome=outcome,
                    elapsed_s=now-self.start, ttft_s=ttft, prompt_tokens=prompt,
                    completion_tokens=completion, cached_tokens=cached,
                    engine_prompt_s=prompt_ms/1000 if number(prompt_ms) and prompt_ms > 0 else None,
                    engine_decode_s=decode_ms/1000 if number(decode_ms) and decode_ms > 0 else None,
                    prefill_tps=1000*prompt_n/prompt_ms if number(prompt_n) and number(prompt_ms) and prompt_ms > 0 else None,
                    delivery_tps=delivery,
                    end_to_end_tps=completion/(now-self.start) if number(completion) and completion > 0 and now > self.start else None,
                    decode_tps=1000*predicted_n/decode_ms if number(predicted_n) and number(decode_ms) and decode_ms > 0 else None)
        self.monitor.enqueue(("end", vals))


resource_monitor = ResourceMonitor()


def timed(metric, identity=None, group="all"):
    """Report duration from a module without changing its return/error contract."""
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            try:
                ident = identity(*args, **kwargs) if identity else resource_monitor.identity()
            except Exception:
                ident = ("unknown", "unknown", "unknown")
            started = time.monotonic()
            outcome = "failed"
            try:
                result = fn(*args, **kwargs)
                data = result
                if isinstance(result, str) and len(result) <= MAX_PAYLOAD_CLASSIFY_CHARS:
                    try:
                        data = json.loads(result)
                    except (ValueError, TypeError):
                        pass
                if isinstance(data, dict) and (data.get("cancelled") or data.get("status") == "cancelled"):
                    outcome = "cancelled"
                elif isinstance(data, dict) and (data.get("error") or data.get("exit_code", 0) not in (None, 0)
                                                  or str(data.get("status")) in {"failed", "error", "partial", "timeout", "not_executed"}):
                    outcome = "failed"
                else:
                    outcome = "ok"
                return result
            finally:
                resource_monitor.report(metric, time.monotonic()-started, identity=ident, outcome=outcome, group=group)
        return wrapped
    return decorate
