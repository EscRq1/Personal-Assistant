"""Main-turn execution evidence, independent of the engine and task budget ledger.

An intent without a receipt is uncertain, not a replay instruction. The
journal does not make external side effects atomic with task checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextvars import ContextVar
from threading import RLock

from adaptive_routing.routing_intent import routing_intent

receipt_sink = ContextVar("execution_receipt_sink", default=None)

MAX_LOG_BYTES = 64 * 1024 * 1024
MAX_READ_CHARS = 24000
DEFAULT_READ_CHARS = 6000
MAX_LOG_ROWS = 64
MAX_LABEL_CHARS = 180
COMPACT_AT_CHARS = 1800
OUTPUT_HEAD_CHARS = 400
OUTPUT_TAIL_CHARS = 800
SHELL_TOOLS = {"sandbox_exec", "swarm_exec", "repo_inspect"}
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"
ANSWER_LINE = re.compile(r"(?m)^[ \t]*<answer>")

INSPECT_LOG_SCHEMA = {"type": "function", "function": {
    "name": "inspect_tool_log",
    "description": ("Inspect current/resumed-turn tool receipt metadata or retrieve an original sandbox/repository result "
                    "by exact call_id. Never rerun a command solely to recover its output. "
                    "Without call_id list recent receipts. Output is paged by character offset; "
                    "executor truncation is preserved. No other chats or permission-gated evidence."),
    "parameters": {"type": "object", "properties": {
        "call_id": {"type": "string"},
        "offset": {"type": "integer", "minimum": 0},
        "max_chars": {"type": "integer", "minimum": 1, "maximum": MAX_READ_CHARS},
    }, "additionalProperties": False}}}


def object_value(value):
    try:
        obj = json.loads(value) if isinstance(value, str) else value
        return obj if isinstance(obj, dict) else {}
    except (ValueError, TypeError):
        return {}


def outcome(value):
    obj = object_value(value)
    status = obj.get("status")
    status = status if isinstance(status, str) else ""
    if status in {"not_executed", "denied", "declined", "expired"} or obj.get("approved") is False:
        return "not_executed"
    if obj.get("cancelled") or status == "cancelled":
        return "cancelled"
    if obj.get("error") or obj.get("timed_out") or obj.get("exit_code", 0) not in (None, 0) or status in {"failed", "error", "timeout"}:
        return "failed"
    return "returned"  # Returning a receipt is not proof of task completion.


def label(value, fallback):
    return " ".join(str(value or fallback).split())[:MAX_LABEL_CHARS]


def scope(control):
    stage = control.active_stage()
    node = control.active_dag_node()
    return {"task_id": control.logical_task_id if control.task_declared else "",
            "stage_id": stage["id"] if stage else "",
            "stage_title": label(stage["title"], stage["id"]) if stage else "General work",
            "node_id": node.id if node else "",
            "node_title": label(node.task, node.id) if node else "",
            "attempt": node.attempts if node else 0}


def action_key(name, args):
    args = {k: v for k, v in args.items() if k not in {"summary", "stage_id"}}
    return hashlib.sha256(json.dumps([name, args], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class ExecutionJournal:
    def __init__(self, control, emit):
        self.control = control
        self.emit = emit
        self.path = (control.journal.parent / "tool_journals" / (control.journal.stem + ".jsonl")
                     if control.journal else None)
        self.calls = {}
        self.args = {}
        self.originals = {}
        self.uncertain = set()
        self.bytes = self.path.stat().st_size if self.path and self.path.is_file() else 0
        self.failed = False
        self.lock = RLock()

    def _write(self, value):
        if self.path is None:
            return
        data = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        if self.bytes + len(data) > MAX_LOG_BYTES:
            raise OSError("execution journal size limit reached")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        self.bytes += len(data)

    def begin(self, calls):
        if not calls:
            return
        if self.failed:
            raise OSError("prior execution receipt could not be saved")
        if self.control.journal:
            path = self.control.journal.parent / "tool_journals" / (self.control.journal.stem + ".jsonl")
            if path != self.path:
                self.path = path
                self.bytes = path.stat().st_size if path.exists() else 0
        rows = []
        blocked = False
        for call in calls:
            fn = call.get("function") or {}
            name, args = fn.get("name", ""), object_value(fn.get("arguments"))
            row = {**scope(self.control), "call_id": call["id"], "tool": name,
                   "label": label(args.get("summary"), name), "status": "requested",
                   "action_key": action_key(name, args), "time": time.time()}
            if row["action_key"] in self.uncertain and routing_intent(name, args) != "inspection":
                blocked = True
            self.args[row["call_id"]] = args
            rows.append(row)
        if rows:
            # Ensure a same-context owner exists even if a direct turn crashes
            # after its first tool request but before its first observation.
            if self.path and not self.path.exists():
                self.control.checkpoint(force=True)
            self._write({"event": "intent", "calls": rows})
        for row in rows:
            self.calls[row["call_id"]] = row
            self.emit({"kind": "call", **row})
        if blocked:
            raise ValueError("Previous execution outcome uncertain; inspect current workspace instead of repeating this action.")

    def finish(self, message):
        with self.lock:
            return self._finish(message)

    def _finish(self, message):
        ident = message.get("tool_call_id")
        row = self.calls.get(ident)
        if row is None:
            return message
        if row["status"] != "requested":
            if ident in self.originals:
                return {**message, "content": compact_result(self.originals[ident], ident, row["tool"], self.args.get(ident, {}))}
            return message
        raw = message.get("content")
        status = outcome(raw)
        if status == "returned" and object_value(raw).get("exit_code") == 0:
            status = "succeeded"
        result = {**row, "status": status, "elapsed": max(0, time.time() - row["time"])}
        shell = row["tool"] in SHELL_TOOLS and isinstance(raw, str)
        try:
            self._write({"event": "receipt", **result, **({"content": raw} if shell else {})})
        except OSError:
            self.failed = True
            self.control.flag("execution_journal_failed")
            self.emit({"kind": "call", **result, "status": "receipt_not_saved"})
            # Do not lose evidence if disk is full. No compaction without a saved receipt.
            self.calls[ident] = {**result, "status": "receipt_not_saved"}
            return message
        self.calls[ident] = result
        self.emit({"kind": "call", **result})
        if not shell:
            return message
        self.originals[ident] = raw
        return {**message, "content": compact_result(raw, ident, row["tool"], self.args.get(ident, {}))}

    def executor_receipt(self, result):
        # Called by the executor thread immediately after each operation, before
        # the batch or cancellation bridge returns. Do not mutate the prompt here.
        self.finish(result)

    def resume_notice(self, previous_id, checkpointed):
        if not self.path or not previous_id or not all(c in "0123456789abcdef" for c in previous_id):
            return None
        old = self.path.with_name(previous_id + ".jsonl")
        if not old.is_file() or old.is_symlink():
            return None
        if old.stat().st_size > MAX_LOG_BYTES:
            return "Previous execution journal exceeds its read limit; reconcile workspace before retrying."
        pending, uncheckpointed = {}, []
        try:
            with old.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        # Torn final record: preceding durable intents remain uncertain.
                        break
                    if entry.get("event") == "intent":
                        for row in entry["calls"]:
                            pending[row["call_id"]] = row
                    elif entry.get("event") == "uncertain":
                        for row in entry.get("calls", []):
                            uncheckpointed.append(row)
                    elif entry.get("event") == "receipt":
                        row = pending.pop(entry["call_id"], None)
                        if row and row["tool"] in SHELL_TOOLS and isinstance(entry.get("content"), str):
                            self.calls[row["call_id"]] = {k: v for k, v in entry.items() if k not in {"event", "content"}}
                            self.originals[row["call_id"]] = entry["content"]
                        if row and entry.get("status") != "not_executed" and row["call_id"] not in checkpointed and row["tool"] in SHELL_TOOLS:
                            uncheckpointed.append(row)
        except OSError:
            return "Previous execution journal unavailable; reconcile workspace before retrying."
        uncertain = [r for r in pending.values() if r["tool"] in SHELL_TOOLS] + uncheckpointed
        if not uncertain:
            return None
        # Persist unresolved operation keys through additional stop/resume cycles.
        self.uncertain.update(row["action_key"] for row in uncertain)
        try:
            self._write({"event": "uncertain", "calls": uncertain[-MAX_LOG_ROWS:]})
        except OSError:
            self.failed = True
            self.control.flag("execution_journal_failed")
        return ("Previous tool operations may have executed without a durable task receipt. "
                "Do not repeat them blindly; inspect existing artifacts and report partial work "
                "if reconciliation is impossible. No automatic replay. Calls: " +
                json.dumps([{"call_id": row["call_id"], "tool": row["tool"], "label": row["label"]}
                            for row in uncertain[-MAX_LOG_ROWS:]], ensure_ascii=False))

    def inspect(self, call_id=None, offset=0, max_chars=DEFAULT_READ_CHARS):
        if type(offset) is not int or offset < 0 or type(max_chars) is not int or not 1 <= max_chars <= MAX_READ_CHARS:
            raise ValueError("Invalid log paging limits")
        if call_id is None:
            rows = list(self.calls.values())
            return {"calls": [{k: v for k, v in row.items() if k != "action_key"}
                              for row in rows[-MAX_LOG_ROWS:]], "omitted": max(0, len(rows)-MAX_LOG_ROWS)}
        if not isinstance(call_id, str) or call_id not in self.calls:
            raise ValueError("Unknown call ID in current or resumed turn")
        row = {k: v for k, v in self.calls[call_id].items() if k != "action_key"}
        raw = self.originals.get(call_id)
        if raw is None:
            return {"receipt": row, "note": "No shell/repository output archived for this receipt."}
        end = min(len(raw), offset + max_chars)
        return {"receipt": row, "output": raw[offset:end], "offset": offset, "total_chars": len(raw),
                "next_offset": end if end < len(raw) else None}


def compact_result(raw, ident, name, args):
    """Only compact long, known modification/test results before first submission.
    Inspection results and unknown commands retain original evidence.
    """
    if name not in {"sandbox_exec", "swarm_exec"} or routing_intent(name, args) not in {"modification", "verification"}:
        return raw
    obj = object_value(raw)
    if not obj or outcome(raw) != "returned" or obj.get("exit_code") != 0:
        return raw
    changed = False
    for key in ("stdout", "stderr"):
        value = obj.get(key)
        if isinstance(value, str) and len(value) > COMPACT_AT_CHARS:
            obj[key] = value[:OUTPUT_HEAD_CHARS] + "\n[output excerpt; inspect_tool_log for original]\n" + value[-OUTPUT_TAIL_CHARS:]
            changed = True
    if not changed:
        return raw
    obj.update(output_compacted=True, output_log_call_id=ident)
    return json.dumps(obj, ensure_ascii=False)


class TurnMessages(list):
    """Capture results once at the main conversation boundary, not in executors."""
    def __init__(self, messages, journal):
        super().__init__(messages)
        self.journal = journal
        self.observations = []

    def append(self, message):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                self.journal.args[call["id"]] = object_value(call.get("function", {}).get("arguments"))
        original = message
        if message.get("role") == "tool":
            message = self.journal.finish(message)
        super().append(message)
        ident = original.get("tool_call_id")
        if original.get("role") == "tool" and ident in self.journal.calls:
            name = self.journal.calls[ident]["tool"]
            feedback = self.journal.control.observe(name, ident, self.journal.args.get(ident, {}), original.get("content"))
            self.observations.append((name, feedback))

    def drain_observations(self):
        observations, self.observations = self.observations, []
        return observations

    def extend(self, messages):
        for message in messages:
            self.append(message)


def final_text(text):
    """A marker is presentation only; backend must confirm no tools remain."""
    marker = ANSWER_LINE.search(text)
    if marker and (not text[:marker.start()].strip() or text.rstrip().endswith(ANSWER_CLOSE)):
        text = text[marker.end():]
        if text.rstrip().endswith(ANSWER_CLOSE):
            text = text.rstrip()[:-len(ANSWER_CLOSE)]
    return text


class PresentationRound:
    """Detect line-leading markers across chunks; never commit speculative content.

    An inline mention of the tag is ordinary text. The system prompt requests
    the marker at the very start, but a preceding progress line is tolerated.
    """
    def __init__(self, eligible):
        self.eligible = eligible
        self.prefix = ""
        self.line_start = True
        self.marked = False
        self.tail = ""

    def feed(self, chunk):
        if not self.eligible:
            return {"work_text": chunk}
        event = {}
        if not self.marked:
            self.prefix += chunk
            marker = next((m for m in ANSWER_LINE.finditer(self.prefix)
                           if m.start() > 0 or self.line_start), None)
            if marker:
                if marker.start():
                    event["work_text"] = self.prefix[:marker.start()]
                self.marked = True
                chunk = self.prefix[marker.end():]
                self.prefix = ""
                event["answer_started"] = True
            else:
                # Retain enough characters for a marker split across chunks.
                n = max(0, len(self.prefix) - len(ANSWER_OPEN) - 1)
                value, self.prefix = self.prefix[:n], self.prefix[n:]
                if value:
                    if "\n" in value:
                        self.line_start = not value.rsplit("\n", 1)[1].strip(" \t")
                    else:
                        self.line_start = self.line_start and not value.strip(" \t")
                    return {"work_text": value}
                return None
        self.tail += chunk
        # Keep a short suffix until the phase ends so split closing tags are
        # never rendered as final content.
        n = max(0, len(self.tail)-len(ANSWER_CLOSE))
        if n:
            event["answer_preview"], self.tail = self.tail[:n], self.tail[n:]
        return event or None
