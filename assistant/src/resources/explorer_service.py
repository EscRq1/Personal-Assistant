"""One CPU-only LFM3 server, shared by two independently reserved sequences.

The server is started lazily if operator paths are configured; otherwise connect
to an operator-managed localhost llama-server. Never use the assistant router.
"""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace


from swarm.agent_config import EXPLORER_SLOT_COUNT
from resources.resource_monitor import resource_monitor, timed

HTTP_PROBE_SECONDS = 3
POLL_SECONDS = 0.25
TEMPLATE_TOKEN_MARGIN = 32
DRAFT_CAPABILITY_PROBE_TIMEOUT_SECONDS = 10
SERVER_STOP_TIMEOUT_SECONDS = 5


def server_command(config, binary, model):
    command = [binary, "-m", model, "--alias", config.model_alias,
            "--host", "127.0.0.1", "--port", str(config.port),
            "-c", str(config.slots * config.context_size), "-np", str(config.slots),
            "--no-kv-unified", "--no-context-shift", "--slots", "--jinja",
            "-ngl", "0", "-t", str(config.threads), "-tb", str(config.threads_batch)]
    if config.speculation == "dflash2":
        command += ["-md", config.draft_model_path, "--spec-type", "draft-dflash2",
                    "--spec-draft-n-max", str(config.draft_tokens), "-ngld", "0", "-fa", "on"]
    return command


def server_environment(binary):
    """Resolve colocated llama.cpp libraries in the child process only."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    directory = str(Path(binary).resolve().parent)
    inherited = env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [directory] + [path for path in inherited if path and path != directory])
    return env


class ExplorerGenerationLimit(ValueError):
    pass


class ExplorerContextLimit(ValueError):
    pass


class ExplorerService:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.config = None
        self.slots = [threading.Lock() for _ in range(EXPLORER_SLOT_COUNT)]

    @staticmethod
    def _url(config, path):
        return f"http://127.0.0.1:{config.port}{path}"

    def _get(self, config, path):
        import requests
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(self._url(config, path), timeout=HTTP_PROBE_SECONDS, allow_redirects=False)
            response.raise_for_status()
            return response.json()

    def _probe(self, config):
        rows = self._get(config, "/slots")
        if not isinstance(rows, list) or len(rows) != config.slots:
            raise RuntimeError("Explorer server must expose exactly two slots")
        if {r.get("id") for r in rows} != set(range(config.slots)) or any(
                r.get("n_ctx") != config.context_size for r in rows):
            raise RuntimeError(f"Explorer server must report {config.context_size} context tokens per slot")
        models = self._get(config, "/v1/models")
        if not any(r.get("id") == config.model_alias for r in models.get("data", [])):
            raise RuntimeError("Explorer server does not advertise configured LFM3 alias")
        return rows

    @timed("cpu.explorer.ensure_s", identity=lambda self, config, cancel: resource_monitor.identity(config.model_alias, cpu=True, configuration=str(config)))
    def ensure(self, config, cancel):
        import requests
        with self.lock:
            if cancel.is_set():
                raise InterruptedError("Explorer cancelled")
            if self.config is not None and self.config != config:
                raise RuntimeError("Explorer configuration changed; restart the backend")
            try:
                self._probe(config)
                if config.speculation == "dflash2" and self.process is None:
                    raise RuntimeError("DFlash2 requires the app-managed server; external service cannot be verified")
                self.config = config
                return
            except requests.RequestException:
                pass
            binary, model = config.server_binary, config.model_path
            config.validate_paths()
            if self.process is None or self.process.poll() is not None:
                if not binary or not model or not Path(model).is_file():
                    raise RuntimeError("Start the dedicated LFM3 CPU server or configure ASSISTANT_EXPLORER_SERVER and ASSISTANT_EXPLORER_MODEL")
                env = server_environment(binary)
                if config.speculation == "dflash2":
                    help_text = subprocess.run([binary, "--help"], env=env, capture_output=True,
                                               text=True, timeout=DRAFT_CAPABILITY_PROBE_TIMEOUT_SECONDS, check=True)
                    if "draft-dflash2" not in help_text.stdout + help_text.stderr:
                        raise RuntimeError("Explorer llama-server build does not support DFlash2")
                self.process = subprocess.Popen(server_command(config, binary, model), env=env,
                                                stdin=subprocess.DEVNULL)
                self.config = config
            deadline = time.monotonic() + config.startup_timeout
            while not cancel.is_set() and time.monotonic() < deadline:
                exit_code = self.process.poll()
                if exit_code is not None:
                    raise RuntimeError(f"LFM3 CPU server exited (code {exit_code}); check terminal logs and llama.cpp version")
                try:
                    self._probe(config)
                    return
                except requests.RequestException:
                    cancel.wait(POLL_SECONDS)
            if cancel.is_set():
                raise InterruptedError("Explorer startup cancelled")
            raise TimeoutError("Explorer CPU server did not become ready")

    def complete(self, config, slot, messages, tools, cancel, *, max_tokens=None):
        import requests
        if not 0 <= slot < EXPLORER_SLOT_COUNT:
            raise ValueError("Invalid explorer CPU slot")
        max_tokens = config.max_report_tokens if max_tokens is None else max_tokens
        self.ensure(config, cancel)
        with self.slots[slot]:
            if cancel.is_set():
                raise InterruptedError("Explorer cancelled")
            # After a client timeout/cancellation never hand a still-running
            # physical sequence to another task. Other slots remain usable.
            deadline = time.monotonic() + config.request_timeout
            while True:
                row = next(r for r in self._probe(config) if r["id"] == slot)
                if row.get("is_processing") is False:
                    break
                if cancel.is_set() or time.monotonic() >= deadline:
                    raise RuntimeError("Explorer physical slot has not drained")
                cancel.wait(POLL_SECONDS)
            if cancel.is_set():
                raise InterruptedError("Explorer cancelled")
            # Keep template options identical in token counting and inference,
            # and identical across both explorer phases for prefix reuse.
            template_args = {"messages": messages, "tools": tools, "tool_choice": "auto",
                             "parallel_tool_calls": False,
                             "chat_template_kwargs": {"enable_thinking": config.enable_thinking}}
            payload = {"model": config.model_alias, **template_args,
                       "id_slot": slot, "cache_prompt": True, "stream": False,
                       "temperature": 0.1, "top_k": 50, "max_tokens": max_tokens}
            with requests.Session() as session:
                session.trust_env = False
                # Count the actual rendered prompt including tool schemas.
                # Fail closed if this engine cannot safely count its template.
                rendered = session.post(self._url(config, "/apply-template"),
                    json=template_args,
                    timeout=HTTP_PROBE_SECONDS, allow_redirects=False)
                rendered.raise_for_status()
                prompt = rendered.json()["prompt"]
                tokens = session.post(self._url(config, "/tokenize"),
                    json={"content": prompt, "add_special": True, "parse_special": True},
                    timeout=HTTP_PROBE_SECONDS, allow_redirects=False)
                tokens.raise_for_status()
                if len(tokens.json()["tokens"]) + max(max_tokens, config.max_report_tokens) + TEMPLATE_TOKEN_MARGIN > config.context_size:
                    raise ExplorerContextLimit(f"Explorer prompt exceeds {config.context_size // 1024}K context with output reserve")
                if cancel.is_set():
                    raise InterruptedError("Explorer cancelled")
                span = resource_monitor.begin_inference(resource_monitor.identity(config.model_alias, cpu=True, configuration=str(config)), "explorer", device="cpu")
                outcome = "failed"
                try:
                    response = session.post(self._url(config, "/v1/chat/completions"), json=payload,
                                            timeout=(HTTP_PROBE_SECONDS, config.request_timeout), allow_redirects=False)
                    response.raise_for_status()
                    body = response.json()
                    # Non-streaming response: usage/native timings only, no TTFT.
                    span.observe({k: v for k, v in body.items() if k != "choices"})
                    outcome = "ok"
                finally:
                    span.end("cancelled" if cancel.is_set() else outcome)
                choice = body["choices"][0]
                usage = body.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                print(f"[EXPLORER INFERENCE] slot={slot} thinking_requested={config.enable_thinking} "
                      f"max_tokens={max_tokens} generated={usage.get('completion_tokens', 'unknown')} "
                      f"reasoning_tokens={details.get('reasoning_tokens', 'unknown')} "
                      f"finish={choice.get('finish_reason', 'unknown')}", flush=True)
            if cancel.is_set():
                raise InterruptedError("Explorer cancelled")
            if choice.get("finish_reason") == "length":
                raise ExplorerGenerationLimit("Explorer generation limit reached; incomplete call not executed")
            return choice["message"]

    def close(self):
        with self.lock:
            process, self.process = self.process, None
            self.config = None
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=SERVER_STOP_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


explorer_service = ExplorerService()
atexit.register(explorer_service.close)


class ExplorerClient:
    """Logical slot handle, owned by LiveSwarm; the model outlives the swarm."""
    def __init__(self, config, slot, service=None):
        self.config = config
        self.spec = SimpleNamespace(slot=slot, context_size=config.context_size)
        self.service = service or explorer_service

    def complete(self, messages, tools, cancel, *, max_tokens=None):
        return self.service.complete(self.config, self.spec.slot, messages, tools, cancel, max_tokens=max_tokens)

    def close(self):
        # Cancellation is cooperative; never shut down a shared model on behalf
        # of a single worker. The request timeout bounds interrupted requests.
        pass
