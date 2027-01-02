"""Independent agent HTTP streams sharing an already-loaded router model.

No subprocess, GGUF load, GPU assignment, model unload, or router termination
exists here. close() aborts only this client's socket. The resource lease verifies
server-side quiescence before another GPU resource may be selected.
"""
from __future__ import annotations

import atexit
import http.client
import json
import socket
import threading
import time
import uuid
from urllib.parse import urlsplit

from resources.reasoning_capabilities import apply_effort_policy
from resources.resource_monitor import resource_monitor
from adaptive_routing.agent_control import estimate_prompt_tokens
from swarm.worker_types import generation_reserve

# Module policy and limits (preserve defaults unless intentionally tuning).
CONNECT_TIMEOUT_SECONDS = 5
MAX_SLOT_INDEX_EXCLUSIVE = 16

_clients = set()
_registry_lock = threading.Lock()


def stop_shared_clients():
    with _registry_lock:
        clients = list(_clients)
    for client in clients:
        client.close()


class SharedModelClient:
    monitor_role = "worker"
    def __init__(self, config, spec, log_path, *, router_url, router):
        self.router = router
        self.config, self.spec, self.log_path = config, spec, log_path
        self.url = router_url.rstrip("/")
        self.model = config.shared_model.alias
        self._lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._socket = self._connection = None
        self._stopped = False
        self.failed = False
        self.adaptive_control = None
        self.adaptive_effort = None
        self.adaptive_final = False
        with _registry_lock:
            _clients.add(self)

    def attach(self, cancel):
        with self._lock:
            if self._stopped or self.failed or cancel.is_set():
                raise InterruptedError("Shared client startup cancelled")
        self.log_path.write_text(f"Shared router client: {self.url}; model={self.model}; slot={self.spec.slot}\n"
                                 "No model process is started or owned by this client.\n")
        self.log_path.with_name("connection.json").write_text(json.dumps({
            "backend": "shared", "router_url": self.url, "model": self.model,
            "slot": self.spec.slot}, indent=2) + "\n")

    def close(self):
        with self._lock:
            self._stopped = True
            connection, transport = self._connection, self._socket
        if transport is not None:
            try:
                transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if connection is not None:
            connection.close()
        with _registry_lock:
            _clients.discard(self)

    def wait_idle(self, cancel, timeout):
        self.router.sessions.wait_idle(timeout, cancel, self.spec.slot)

    def complete(self, messages, tools, cancel, max_tokens, on_progress=None, context_size=None):
        # This lock serializes one conversation only. Other clients/slots run
        # concurrently and never acquire ResourceManager.lock during inference.
        with self._request_lock:
            if cancel.is_set():
                raise InterruptedError("Shared request cancelled")
            reserve = generation_reserve(max_tokens)
            physical_capacity = self.spec.context_size
            capacity = physical_capacity if context_size is None else context_size
            if (type(physical_capacity) is not int or physical_capacity < 1
                    or type(capacity) is not int or capacity < 1 or capacity > physical_capacity):
                raise ValueError("Invalid worker context capacity")
            if self.adaptive_control:
                self.adaptive_control.prepare(messages, tools, capacity, reserve=reserve)
                estimated = self.adaptive_control.context_estimate
            else:
                estimated = estimate_prompt_tokens(messages, tools)
            if estimated + reserve > capacity:
                if self.adaptive_control:
                    self.adaptive_control.flag("context_capacity_stop")
                raise ValueError("Worker context capacity estimate exceeded; continue from saved transcript/workspace with a focused assignment.")
            payload = {"model": self.model, "messages": messages, "tools": tools,
                "tool_choice": "auto", "parallel_tool_calls": False,
                "stream": True, "cache_prompt": True, "max_tokens": max_tokens}
            policy = self.config
            payload["chat_template_kwargs"] = {
                "enable_thinking": policy.enable_thinking,
                "reasoning_effort": policy.reasoning_effort}
            # Pass both the API-level value and the template kwarg so an
            # embedded Qwen template sees the explicitly selected role effort.
            payload["reasoning_effort"] = policy.reasoning_effort if policy.enable_thinking else "none"
            if self.adaptive_control:
                caps = self.router.reasoning_capabilities(self.model)
                if cancel.is_set():
                    raise InterruptedError("Shared request cancelled during capability discovery")
                decision = self.adaptive_control.decision(self.adaptive_effort or policy.reasoning_effort,
                    enabled=policy.enable_thinking, final=self.adaptive_final, capabilities=caps,
                    remaining_tokens=min(capacity - estimated, max_tokens)
                    if max_tokens > 0 else capacity - estimated)
                apply_effort_policy(payload, decision)
            payload = self.router.sessions.request(payload, self.spec.slot)
            parts = urlsplit(self.url)
            if parts.scheme not in {"http", "https"} or not parts.hostname:
                raise ValueError("Router URL must be http(s)")
            connection_type = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
            connection = connection_type(parts.hostname, parts.port, timeout=CONNECT_TIMEOUT_SECONDS)
            # A cancellation must not cause http.client.send() to reconnect
            # after close() has closed the explicitly registered socket.
            connection.auto_open = False
            response = None
            with self._lock:
                if self._stopped or self.failed:
                    raise InterruptedError("Shared client is closed")
                self._connection = connection
            span = resource_monitor.begin_inference(resource_monitor.identity(self.model, self.router), self.monitor_role)
            outcome = "failed"
            try:
                connection.connect()
                with self._lock:
                    self._socket = connection.sock
                    if self._stopped or cancel.is_set():
                        raise InterruptedError("Shared request cancelled before headers")
                    connection.sock.settimeout(self.config.request_timeout)
                path = parts.path.rstrip("/") + "/v1/chat/completions"
                connection.request("POST", path, body=json.dumps(payload).encode(), headers={
                    "Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
                response = connection.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"Shared model HTTP {response.status}: " + response.read(4000).decode("utf-8", "replace"))
                content, reasoning, calls = [], [], {}
                size, finish = 0, None
                while True:
                    if cancel.is_set():
                        raise InterruptedError("Shared request cancelled")
                    raw = response.readline()
                    if not raw:
                        break
                    size += len(raw)
                    if size > self.config.max_transcript_bytes:
                        raise ValueError("Shared response exceeded byte limit")
                    if not raw.startswith(b"data:"):
                        continue
                    if on_progress:
                        on_progress()
                    data = raw[5:].strip()
                    if data == b"[DONE]":
                        break
                    event = json.loads(data)
                    span.observe(event)
                    if event.get("error"):
                        raise RuntimeError("Shared inference error: " + str(event["error"]))
                    if self.adaptive_control:
                        self.adaptive_control.usage(event.get("usage"))
                    if not event.get("choices"):
                        continue
                    choice = event["choices"][0]
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                    for item in delta.get("tool_calls") or []:
                        index = item.get("index", 0)
                        if type(index) is not int or not 0 <= index < MAX_SLOT_INDEX_EXCLUSIVE:
                            raise ValueError("Invalid shared tool index")
                        call = calls.setdefault(index, {"id": "", "type": "function",
                            "function": {"name": "", "arguments": ""}})
                        if item.get("id"):
                            call["id"] = item["id"]
                        for key in ("name", "arguments"):
                            call["function"][key] += (item.get("function") or {}).get(key) or ""
                if finish is None:
                    raise RuntimeError("Shared stream ended without a finish reason")
                message = {"role": "assistant", "content": "".join(content) or None}
                if any(reasoning):
                    message["reasoning_content"] = "".join(reasoning)
                if calls:
                    message["tool_calls"] = []
                    for index in sorted(calls):
                        value = calls[index]
                        value["id"] = value["id"] or "call_" + uuid.uuid4().hex
                        message["tool_calls"].append(value)
                outcome = "ok"
                return message, finish
            except BaseException:
                # Do not assign fresh work to a slot whose previous stream
                # ended ambiguously. Other healthy clients can still run; the
                # lease will verify that all server-side inference has drained.
                self.failed = True
                raise
            finally:
                span.end("cancelled" if cancel.is_set() else outcome)
                if response is not None:
                    response.close()
                connection.close()
                with self._lock:
                    self._connection = self._socket = None


atexit.register(stop_shared_clients)
