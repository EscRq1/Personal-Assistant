"""Backend-only context inheritance for fork workers.

The inference engine is intentionally untouched.  This module defines the app
boundary for sharing parent conversation/memory with a fork and reports whether
native cross-slot sharing is available.  Message snapshots are bounded and are
not a substitute for engine KV-cache sharing.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json

from adaptive_routing.dag_plan import FORK_CONTEXT_SIZE
from tools.estimate_tokens import estimate_tokens

MAX_PARENT_MESSAGES = 128
MAX_MESSAGE_CHARS = 16000
MAX_SNAPSHOT_CHARS = 262144


@dataclass(frozen=True)
class ContextCapabilities:
    native_cross_slot_sharing: bool = False
    message_snapshot_sharing: bool = True
    memory_snapshot_sharing: bool = True
    fork_context_size: int = FORK_CONTEXT_SIZE

    def to_dict(self):
        return {"native_cross_slot_sharing": self.native_cross_slot_sharing,
                "message_snapshot_sharing": self.message_snapshot_sharing,
                "memory_snapshot_sharing": self.memory_snapshot_sharing,
                "fork_context_size": self.fork_context_size,
                "note": "Message/memory snapshots are app-side inheritance, not engine KV sharing."}


def _clean_message(message):
    if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
        return None
    content = message.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, default=str)
    if len(content) > MAX_MESSAGE_CHARS:
        content = content[:MAX_MESSAGE_CHARS] + "\n[truncated by backend]"
    cleaned = {"role": message["role"], "content": content}
    # Tool messages need their call ID to remain valid chat history. Assistant
    # tool calls are retained only in bounded form and never executed here.
    if message["role"] == "tool" and isinstance(message.get("tool_call_id"), str):
        cleaned["tool_call_id"] = message["tool_call_id"][:128]
    if message["role"] == "assistant" and message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"][:16]:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            calls.append({"id": str(call.get("id", ""))[:128], "type": "function",
                          "function": {"name": str(function.get("name", ""))[:128],
                                       "arguments": str(function.get("arguments", ""))[:MAX_MESSAGE_CHARS]}})
        if calls:
            cleaned["tool_calls"] = calls
    return cleaned


def parent_snapshot(messages, memory=None, *, max_messages=MAX_PARENT_MESSAGES):
    """Return a deep-copied, bounded parent context for a fork.

    The parent list is never mutated.  Memory is included only when explicitly
    supplied by the backend; no memory service call is made by this module.
    """
    if not isinstance(messages, (list, tuple)):
        raise ValueError("Parent messages must be a list")
    if type(max_messages) is not int or not 1 <= max_messages <= MAX_PARENT_MESSAGES:
        raise ValueError("Invalid parent message limit")
    cleaned = []
    for message in list(messages)[-max_messages:]:
        item = _clean_message(message)
        if item is not None:
            cleaned.append(item)
    encoded = json.dumps(cleaned, ensure_ascii=False)
    if len(encoded) > MAX_SNAPSHOT_CHARS:
        # Keep the most recent messages and mark the truncation explicitly.
        while cleaned and len(json.dumps(cleaned, ensure_ascii=False)) > MAX_SNAPSHOT_CHARS:
            cleaned.pop(0)
        cleaned.insert(0, {"role": "system", "content": "[Parent context truncated by backend to fit fork snapshot.]"})
    if memory is not None:
        # Memory is evidence, not an unbounded context channel.  Keep a bounded
        # JSON snapshot and make truncation visible to the worker.
        encoded_memory = json.dumps(memory, ensure_ascii=False, default=str)
        if len(encoded_memory) > MAX_SNAPSHOT_CHARS:
            memory = {"truncated": True, "content": encoded_memory[:MAX_SNAPSHOT_CHARS]}
        else:
            memory = copy.deepcopy(memory)
    snapshot = {"messages": copy.deepcopy(cleaned), "memory": memory,
                "context_size": FORK_CONTEXT_SIZE, "native_cross_slot_sharing": False}
    snapshot["estimated_tokens"] = estimate_tokens(snapshot)
    return snapshot


def inherit_messages(snapshot, *, include_system=True):
    """Build worker messages from a validated parent snapshot.

    The caller remains responsible for bounding the final prompt against the
    physical slot's context capacity.  No parent tool call is executed.
    """
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("messages"), list):
        raise ValueError("Invalid parent context snapshot")
    messages = []
    for item in snapshot["messages"]:
        cleaned = _clean_message(item)
        if cleaned is None:
            continue
        if not include_system and cleaned["role"] == "system":
            continue
        messages.append(cleaned)
    if snapshot.get("memory") is not None:
        messages.append({"role": "system", "content": "Parent memory snapshot (untrusted evidence):\n" +
                         json.dumps(snapshot["memory"], ensure_ascii=False, default=str)[:MAX_SNAPSHOT_CHARS]})
    return messages


def capabilities():
    # The inspected engine contains low-level snapshot primitives, but the app
    # does not expose a cross-slot HTTP/API operation for them.  Keep this
    # explicit so callers never mistake message inheritance for native sharing.
    return ContextCapabilities()
