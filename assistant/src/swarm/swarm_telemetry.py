"""Bounded, request-scoped telemetry for the live swarm dashboard.

Only metadata and short previews cross the backend/frontend boundary. Model
reasoning, complete transcripts, and journal contents remain in worker journals.
"""
from __future__ import annotations

from copy import deepcopy
import json
import threading
import time

# Module policy and limits (preserve defaults unless intentionally tuning).
MAX_TELEMETRY_DEPTH = 5
MAX_TELEMETRY_ITEMS = 40


MAX_TOOL_EVENTS = 80
MAX_MESSAGES = 80
MAX_ARGUMENTS = 1200
MAX_RESULT = 1200
MAX_MESSAGE_TEXT = 640
_SENSITIVE_KEYS = {"reasoning", "reasoning_content", "transcript", "journal", "messages"}


def _safe(value, depth=0):
    """Make a small JSON-safe preview without copying an entire transcript."""
    if depth > MAX_TELEMETRY_DEPTH:
        return "[truncated]"
    if isinstance(value, dict):
        result = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= MAX_TELEMETRY_ITEMS:
                result["..."] = "[truncated]"
                break
            key = str(key)
            result[key] = "[omitted]" if key.lower() in _SENSITIVE_KEYS else _safe(item, depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [_safe(item, depth + 1) for item in value[:40]]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value
    return str(value)


def _preview(value, limit):
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(_safe(value), ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) > limit:
        return text[:limit] + "…"
    return text


def _arguments(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return {"raw": value}
    return value if isinstance(value, dict) else {"value": value}


class SwarmTelemetry:
    """Thread-safe bounded event state shared by workers and the coordinator."""

    def __init__(self, ctx, batch_id, on_change=None):
        self.ctx = ctx
        self.batch_id = batch_id
        self.on_change = on_change
        self.lock = threading.RLock()
        self.revision = 0
        self.tools = []
        self.messages = []

    def _changed(self):
        with self.lock:
            self.revision += 1
            callback = self.on_change
        if callback is not None:
            try:
                callback()
            except Exception:
                # Telemetry must never interrupt worker execution or scheduling.
                pass

    @staticmethod
    def _call_key(actor, call):
        function = call.get("function") or {} if isinstance(call, dict) else {}
        if not isinstance(function, dict):
            function = {}
        call_id = call.get("id") if isinstance(call, dict) else None
        return f"{actor}:{call_id or function.get('name') or 'unknown'}"

    def tool_start(self, actor, call, arguments=None):
        if not isinstance(call, dict):
            return
        function = call.get("function") or {}
        if not isinstance(function, dict):
            return
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            return
        if arguments is None:
            arguments = function.get("arguments", {})
        key = self._call_key(actor, call)
        event = {
            "key": key,
            "id": str(call.get("id") or key),
            "actor": str(actor),
            "name": name.strip(),
            "arguments": _preview(_arguments(arguments), MAX_ARGUMENTS),
            "status": "running",
            "started_at": time.time(),
        }
        with self.lock:
            for index in range(len(self.tools) - 1, -1, -1):
                if self.tools[index]["key"] == key and self.tools[index]["status"] == "running":
                    self.tools[index] = event
                    break
            else:
                self.tools.append(event)
                self.tools = self.tools[-MAX_TOOL_EVENTS:]
        self._changed()

    def tool_finish(self, actor, call, result=None, error=None):
        if not isinstance(call, dict):
            return
        function = call.get("function") or {}
        if not isinstance(function, dict):
            function = {}
        name = function.get("name") if isinstance(function, dict) else None
        key = self._call_key(actor, call)
        with self.lock:
            event = next((item for item in reversed(self.tools)
                          if item["key"] == key and item["status"] == "running"), None)
            if event is None:
                event = {
                    "key": key,
                    "id": str(call.get("id") or key),
                    "actor": str(actor),
                    "name": str(name or "unknown"),
                    "arguments": _preview(_arguments(function.get("arguments", {})), MAX_ARGUMENTS),
                    "status": "running",
                    "started_at": time.time(),
                }
                self.tools.append(event)
            now = time.time()
            failed = error is not None or (isinstance(result, dict) and bool(result.get("error")))
            event.update(status="error" if failed else "completed", finished_at=now,
                         duration_ms=round(max(0, now - event["started_at"]) * 1000, 1),
                         result=_preview(result, MAX_RESULT))
            if error:
                event["error"] = _preview(error, 500)
            self.tools = self.tools[-MAX_TOOL_EVENTS:]
        self._changed()

    def message(self, message):
        if not isinstance(message, dict):
            return
        row = {
            "id": message.get("id"),
            "from": message.get("from"),
            "to": message.get("to"),
            "text": _preview(message.get("text", ""), MAX_MESSAGE_TEXT),
            "delivery": message.get("delivery", "queued"),
            "reply_to": message.get("reply_to"),
        }
        with self.lock:
            for index, current in enumerate(self.messages):
                if current.get("id") == row["id"] and current.get("from") == row["from"]:
                    self.messages[index] = row
                    break
            else:
                self.messages.append(row)
                self.messages = self.messages[-MAX_MESSAGES:]
        self._changed()

    def snapshot(self):
        with self.lock:
            return {
                "batch_id": self.batch_id,
                "revision": self.revision,
                "tools": deepcopy(self.tools),
                "messages": deepcopy(self.messages),
            }
