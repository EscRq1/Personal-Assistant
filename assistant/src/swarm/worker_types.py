"""Client-side worker types used by the existing live swarm.

``context_size`` on a worker slot is its configured capacity.  The values below
are logical conversation budgets; selecting a type never resizes an engine slot.
"""
from __future__ import annotations

from copy import deepcopy

STANDARD = "standard"
FORKED = "forked"
EXPLORER = "explorer"
WORKER_TYPES = (STANDARD, FORKED, EXPLORER)
EXPLORER_CONTEXT_SIZE = 64 * 1024
STANDARD_CONTEXT_SIZE = 64 * 1024
FORKED_CONTEXT_SIZE = 192 * 1024
FORK_GENERATION_RESERVE_TOKENS = 4096
FORK_ADMISSION_MARGIN_TOKENS = 1024


def normalize_worker_type(value):
    if value is None:
        return STANDARD
    if value not in WORKER_TYPES:
        raise ValueError("worker_type must be standard, forked or explorer")
    return value


def context_size_for(value):
    return {STANDARD: STANDARD_CONTEXT_SIZE, FORKED: FORKED_CONTEXT_SIZE,
            EXPLORER: EXPLORER_CONTEXT_SIZE}[normalize_worker_type(value)]


def slot_context_size(slot):
    """Read capacity without breaking older/test client doubles."""
    spec = getattr(slot.get("client"), "spec", None)
    if spec is None:
        return STANDARD_CONTEXT_SIZE
    size = getattr(spec, "context_size", STANDARD_CONTEXT_SIZE)
    # Missing attributes occur in legacy test doubles; an explicitly invalid
    # configured capacity must not silently become a 64k slot.
    return size if type(size) is int and size > 0 else 0


def validate_parent_messages(value, *, allow_empty=False):
    """Copy the backend's main-model messages; never accept a context blob."""
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError("Forked workers require a synchronized main conversation snapshot")
    result = []
    for message in value:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Invalid message in main conversation snapshot")
        if "content" not in message and not message.get("tool_calls"):
            raise ValueError("Invalid message content in main conversation snapshot")
        result.append(deepcopy(message))
    return result


class SwarmAdmissionError(ValueError):
    """Structured rejection before a worker task is started."""
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.payload = {"error": code, "status": "not_started", "message": message, **details}


def generation_reserve(max_tokens):
    return max_tokens if max_tokens > 0 else FORK_GENERATION_RESERVE_TOKENS
