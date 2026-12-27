"""Engine selection and native model lifecycles. No additional HTTP proxy."""
import json
import os
import re
import threading
import time
from pathlib import Path
import sys

# Module policy and limits (preserve defaults unless intentionally tuning).
MODEL_PROBE_TIMEOUT_SECONDS = 5
DRAIN_WAIT_SECONDS = 1.5
SLOT_PROBE_TIMEOUT_SECONDS = 0.5
BASALT_MODELS_TIMEOUT_SECONDS = 3
CONTROL_POLL_SECONDS = 0.05
DRAIN_POLL_SECONDS = 0.05
MODEL_LOAD_POLL_SECONDS = 0.2

# Support both direct script execution and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from resources.llama_server_manager import LlamaRouterManager
from swarm.swarm_sessions import ScheduledSessions, StrataSessions
from resources.router_process import RouterProcess, executable


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate config key: {key}")
        data[key] = value
    return data


def read_config(path, *, comments=False):
    text = path.read_text(encoding="utf-8-sig")
    if comments:
        # Basalt accepts // comments. Preserve quoted strings, including URLs.
        text = re.sub(r'("(?:[^"\\]|\\.)*")|//[^\n]*', r'\1', text)
    data = json.loads(text, object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _aliases(names):
    if any(not isinstance(n, str) or not n.strip() or n != n.strip() for n in names):
        raise ValueError("Every model requires a non-empty alias without surrounding whitespace")
    if len(set(names)) != len(names) or "observer" not in names:
        raise ValueError("Provide unique aliases including 'observer'")
    return names


def status(row):
    value = row["status"]
    return value["value"] if isinstance(value, dict) else value


class NativeRouter(RouterProcess):
    session_type = ScheduledSessions
    native = True

    def __init__(self, root, config):
        super().__init__(root, config)
        self.cwd = root
        self.load_timeout = int(os.getenv("ASSISTANT_LOAD_TIMEOUT", "600"))
        if self.load_timeout < 1:
            raise ValueError("ASSISTANT_LOAD_TIMEOUT must be positive")

    def _get(self, endpoint):
        if not self.running():
            raise RuntimeError(f"{self.name} exited unexpectedly")
        response = self.http.get(self.url + endpoint, timeout=MODEL_PROBE_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()

    def load(self, alias, cancel=None):
        # This operation owns the GPU lease. No chat socket exists during a
        # cold load, so interrupt a blocked control POST at the process level.
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Load cancelled")
        done = threading.Event()

        def watch():
            while not done.wait(CONTROL_POLL_SECONDS):
                if cancel.is_set():
                    self.kill()
                    return

        watcher = threading.Thread(target=watch, daemon=True) if cancel is not None else None
        if watcher:
            watcher.start()
        try:
            self._load(alias, cancel)
        except Exception as exc:
            self.kill()
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Load cancelled") from exc
            raise
        finally:
            done.set()
            if watcher:
                watcher.join()
        if cancel is not None and cancel.is_set() and not self.running():
            raise InterruptedError("Load cancelled")

    def wait_drained(self, timeout=DRAIN_WAIT_SECONDS):
        # Only used for a cancelled foreground request without a worker pool.
        deadline = time.monotonic() + timeout
        while self.running() and time.monotonic() < deadline:
            try:
                response = self.http.get(self.url + "/slots", timeout=SLOT_PROBE_TIMEOUT_SECONDS)
                response.raise_for_status()
                slots = response.json()
                if (isinstance(slots, list) and slots
                        and all(isinstance(s, dict) and s.get("is_processing") is False for s in slots)):
                    return True
            except (requests.RequestException, ValueError):
                pass
            time.sleep(DRAIN_POLL_SECONDS)
        return False

    def _control(self, operation, model):
        # A synchronous native load can take minutes. Never hold the process
        # lock across it: shutdown must still be able to stop the server.
        deadline = time.monotonic() + self.load_timeout
        while self.running():
            response = self.http.post(self.url + "/v1/" + operation, json={"model": model},
                                      timeout=self.load_timeout)
            if response.status_code == 409 and time.monotonic() < deadline:
                time.sleep(MODEL_LOAD_POLL_SECONDS)
                continue
            if response.status_code != 200:
                raise RuntimeError(f"{self.name} {operation} {model}: HTTP {response.status_code} "
                                   f"{response.text[:500]}")
            return
        raise RuntimeError(f"{self.name} stopped during {operation}")

    def payload(self, body):
        data = body.copy()
        # Both schedulers pick their own physical slots.
        for key in ("id_slot", "cache_prompt", "parse_tool_calls"):
            data.pop(key, None)
        return data


class BasaltRouterManager(NativeRouter):
    name = "basalt"

    def __init__(self, root, config):
        super().__init__(root, config)
        self.binary = executable(root / "bin" / "basalt")
        doc = read_config(config, comments=True)
        entries = doc.get("models")
        if doc.get("version") != 2 or not isinstance(entries, list):
            raise ValueError("Expected Basalt config version 2 with a models array")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("model"), str) or not entry["model"]:
                raise ValueError("Each Basalt entry must specify a model path")
        self.aliases = _aliases([entry.get("alias") for entry in entries])
        server = doc.get("server", {})
        if not isinstance(server, dict):
            raise ValueError("Expected a Basalt server object")
        if any(server.get(k) for k in ("web-port", "api-key", "api-key-file")):
            raise ValueError("Use a single loopback Basalt listener without API key authentication")

    def start(self):
        interpreter = os.environ.get("BASALT_PYTHON")
        args = ["--python", interpreter] if interpreter else []
        self._launch([self.binary, "serve", "--config", self.models_preset, *args,
                      "--lazy", "--max-loaded-models", "1", "--model-cache-mib", "0"])

    def _ready(self):
        response = self.http.get(self.url + "/v1/models", timeout=BASALT_MODELS_TIMEOUT_SECONDS)
        if response.status_code == 503:
            return False
        response.raise_for_status()
        rows = response.json()["data"]
        for row in rows:
            if status(row) == "failed":
                raise RuntimeError(f"Basalt rejected {row['id']}: {row['status']}")
        return (set(self.aliases) == {r["id"] for r in rows}
                and all(status(r) in ("loaded", "unloaded") for r in rows))

    def models(self):
        if not self.running():
            self.start()
        return self._get("/v1/models")["data"]

    def _load(self, alias, cancel):
        self._control("load", alias)

    def unload(self, alias):
        self._control("unload", alias)
        if any(r["id"] == alias and status(r) != "unloaded" for r in self.models()):
            raise RuntimeError(f"Basalt did not release {alias}")


class StrataRouterManager(NativeRouter):
    session_type = StrataSessions
    name = "strata"

    def __init__(self, root, config):
        super().__init__(root, config)
        # Do not resolve the venv interpreter symlink to the global Python.
        self.python = executable(root / "terminal" / ".venv" / "bin" / "python")
        self.script = root / "terminal" / "serve" / "server.py"
        if not self.script.is_file():
            raise FileNotFoundError(self.script)
        profiles = read_config(config).get("profiles")
        if not isinstance(profiles, dict):
            raise ValueError("Expected a Strata catalog with a profiles object")
        self.aliases = _aliases(list(profiles))
        self.profiles = {}
        for alias, path in profiles.items():
            if not isinstance(path, str) or not path:
                raise ValueError(f"Invalid Strata profile path for {alias}")
            profile = (config.parent / Path(path).expanduser()).resolve()
            doc = read_config(profile)
            if not doc.get("exe") or not isinstance(doc.get("args"), list):
                raise ValueError(f"{profile} needs the exe and args from Strata setup")
            if doc.get("api_key") not in (None, "", "none") or doc.get("api_key_file") or doc.get("api_keys"):
                raise ValueError("Use a loopback Strata profile without API key authentication")
            self.profiles[alias] = profile
        self.active = self.model_id = None

    def start(self):
        # The catalog is available even when no profile owns the GPU.
        if not self.running():
            self.active = self.model_id = None

    def _ready(self):
        if not super()._ready():
            return False
        health = self._get("/health")
        if health.get("service") != "strata" or not health.get("model") or health.get("api_key"):
            raise RuntimeError("Expected a local unauthenticated Strata server")
        self.model_id = health["model"]
        return True

    def models(self):
        loaded = None
        if self.running():
            health = self._get("/health")
            if health["model"] != self.model_id:
                raise RuntimeError("Strata profile changed outside the manager")
            if health["loaded"]:
                loaded = self.active
        return [{"id": name, "status": "loaded" if name == loaded else "unloaded"}
                for name in self.aliases]

    def _load(self, alias, cancel):
        profile = self.profiles[alias]
        if self.active != alias or not self.running():
            self.terminate()
            self._launch([self.python, self.script, "--engine", "strata", "--config",
                          profile, "--lazy"], timeout=self.load_timeout, cancel=cancel)
            self.active = alias
        if not self._get("/health")["loaded"]:
            self._control("load", self.model_id)
        if not self._get("/health")["loaded"]:
            raise RuntimeError(f"Strata did not load {alias}")

    def unload(self, alias):
        if self.running() and alias == self.active:
            self._control("unload", self.model_id)
            if self._get("/health")["loaded"]:
                # An older server may acknowledge unload as unsupported.
                self.terminate()

    def payload(self, body):
        if not self.running() or body["model"] != self.active:
            raise RuntimeError("Strata profile is not active")
        return dict(super().payload(body), model=self.model_id)


ENGINES = {"llama": LlamaRouterManager, "basalt": BasaltRouterManager, "strata": StrataRouterManager}


def create_router():
    name = os.getenv("ASSISTANT_ENGINE", "llama")
    if name not in ENGINES:
        raise ValueError(f"Unknown inference engine: {name}")
    paths = []
    for suffix in ("DIR", "CONFIG"):
        key = name.upper() + "_" + suffix
        value = os.getenv(key)
        if not value:
            raise ValueError(f"Set {key} for {name}")
        paths.append(Path(value).expanduser().resolve())
    return ENGINES[name](*paths)


if __name__ == "__main__":
    try:
        router = create_router()
        print(f"[{router.name}] {router.models_preset} | aliases: {', '.join(router.aliases)}")
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise SystemExit(f"Engine configuration error: {exc}") from exc
