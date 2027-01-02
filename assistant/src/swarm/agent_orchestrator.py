"""Worker pool lifecycle, task scheduling, supervision and candidate integration.

Only worker HTTP clients are created here. The existing assistant conversation
coordinates the pool through LiveSwarm's command loop; no coordinator inference
or separate mission execution path exists.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import asdict, replace
from collections import deque
from statistics import median

from swarm.worker_chat import BRIEF, CHAT_TOOL
from swarm.agent_protocol import TASK_SCHEMA
from swarm.agent_protocol import assignment, workspace_path
from swarm.worker_types import (EXPLORER, FORKED, STANDARD, WORKER_TYPES, context_size_for,
                          normalize_worker_type, slot_context_size, validate_parent_messages,
                          FORK_ADMISSION_MARGIN_TOKENS, generation_reserve, SwarmAdmissionError)
from swarm.agent_runtime import WorkerRuntime, BatchCancellation, ProgressReporter, active_batch, worker_initial_prompt
from swarm.swarm_telemetry import SwarmTelemetry
from swarm.agent_workspace import checkpoint, copy_snapshot, manifest, merge_snapshot
from sandbox.session import SessionState
from resources.explorer_service import ExplorerClient
from resources.resource_monitor import resource_monitor
from adaptive_routing.task_cache import task_cache, scope as cache_scope, safely as cache_safely
from swarm.explorer_runtime import explorer_budget, run_explorer
from common.user_approvals import has_tool_access
from adaptive_routing.agent_control import estimate_prompt_tokens

# Module policy and limits (preserve defaults unless intentionally tuning).
MAX_CONTROL_REASON_CHARS = 2000
MAX_SHARED_CONTEXT_CHARS = 6000
MAX_INSPECT_BYTES = 12000
MAX_REVIEW_REASON_CHARS = 4000
MAX_SWARM_EVENTS = 256
WORKER_MONITOR_POLL_SECONDS = 0.05
MAX_SWARM_ERROR_CHARS = 4000
MAX_WORKER_ERROR_CHARS = 2000
BOARD_RESULT_CHARS = 400
BOARD_BLOCKER_CHARS = 300
BOARD_BLOCKER_COUNT = 2
BOARD_TASK_CHARS = 300
BOARD_DISPOSITION_CHARS = 200
PARTIAL_DISPATCH_ERROR_CHARS = 500
CONTINUATION_RESULT_CHARS = 16000
GPU_DELEGATION_GUIDANCE = (
    "Proactively delegate when work has a useful independent branch: a worker can implement or verify "
    "a distinct module while you work on another, or independently diagnose a difficult bug while you fix a different issue. "
    "GPU workers share model throughput and need snapshot/setup/integration time; prefer solo execution for small, "
    "serial or tightly coupled work. A single worker is often enough. Keep write scopes disjoint."
)
EXPLORER_DELEGATION_GUIDANCE = (
    "Explorers are research agents, not just asynchronous retrieval: they can make several web/memory calls, "
    "compare sources, extract relevant facts and synthesize a compact cited answer to each research question. "
    "Delegate the whole research question, not individual lookups, to offload evidence accumulation and synthesis. "
    "Explorer research is more expensive than direct web_call or memory_call because it adds CPU inference and reporting. "
    "Use direct retrieval when results are needed now. Delegate explorers only when you have independent useful work "
    "to do now and need their findings later in this task; continue that work rather than immediately waiting. "
    "Example: have an explorer check API compatibility or retrieve prior project decisions while you implement unrelated code, "
    "then collect its research before integration."
)

log = logging.getLogger(__name__)


def worker_control_tools(config):
    def function(name, description, properties, required=()):
        return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(required), "additionalProperties": False}}}

    task = deepcopy(TASK_SCHEMA)
    task["properties"]["iterations"]["maximum"] = config.max_iterations
    worker_id = {"type": "string", "description": "Idle GPU worker (e.g. worker1) or CPU explorer (explorer1 or explorer2). For an explorer ID explicitly use worker_type=explorer on the assignment or batch; otherwise omit worker_id for auto-placement."}
    source_task = {"type": "string", "description": "Finished task in this swarm, e.g. agent1. Excludes resume_from."}
    worker_type = {"type": "string", "enum": list(WORKER_TYPES), "default": STANDARD,
                   "description": ("standard: 64k GPU slot; forked: 128k GPU slot with main transcript; explorer: separate 64k CPU research slot, web/memory only, no files. Explorer budgets are backend allocated; assignment iterations are ignored. " + EXPLORER_DELEGATION_GUIDANCE)}
    batch_item = deepcopy(task)
    item_worker_type = {k: v for k, v in worker_type.items() if k != "default"}
    item_worker_type["description"] = "If omitted, inherits the batch worker_type. Use explorer with research_questions or explorer slot IDs. " + item_worker_type["description"]
    batch_item["properties"].update(worker_id=worker_id, source_task=source_task, worker_type=item_worker_type)
    return [
        deepcopy(CHAT_TOOL),
        function("delegate_workers", "Start independent tasks together when two or more useful branches can progress concurrently. "
                                     "Example: delegate a backend change and a frontend change with separate paths and acceptance checks; "
                                     "keep integration or another independent task for yourself. " + GPU_DELEGATION_GUIDANCE + " After partial launch retry only the "
                                     "assignments listed in unstarted_indices (zero-based). Set worker_type=explorer on the batch or individual explorer assignment; omitted item types inherit the batch type. Prefer automatic placement. Example: set worker_type=explorer on the batch; each assignment has task, iterations and research_questions. " + EXPLORER_DELEGATION_GUIDANCE, {
                     "shared_context": BRIEF, "worker_type": worker_type,
                     "assignments": {"type": "array", "items": batch_item, "minItems": 1,
                                     "maxItems": max(1, min(config.max_agents, len(config.workers)) + (config.explorers.slots if config.explorers.enabled else 0))}},
                 ("assignments",)),
        function("delegate_worker", "Start one task from the current candidate or a saved snapshot while you continue useful independent work. "
                                    "Example: delegate unit tests for an existing interface while you implement a separate module; "
                                    "use forked for work needing the parent transcript. " + GPU_DELEGATION_GUIDANCE + " "
                                    "Returns immediately. For explorer set worker_type=explorer and use research_questions; omit worker_id for automatic placement. For explorers, no file/command checks or resume_from. Example: set worker_type=explorer at the call level, assignment.task to API compatibility research, assignment.iterations to 4 and assignment.research_questions to [\"Which API versions are supported?\"]. " + EXPLORER_DELEGATION_GUIDANCE, {
                     "worker_id": worker_id, "shared_context": BRIEF,
                     "assignment": task, "source_task": source_task, "worker_type": worker_type},
                 ("assignment",)),
        function("review_worker", "Resolve a health alert after inspect_worker. Use its review_id. Explain "
                                  "why to continue until reassessment or interrupt to save progress.", {
                     "task_id": {"type": "string"}, "review_id": {"type": "integer", "minimum": 1},
                     "decision": {"type": "string", "enum": ["continue", "interrupt"]},
                     "reason": {"type": "string", "minLength": 1, "maxLength": MAX_CONTROL_REASON_CHARS},
                     "recheck_seconds": {"type": "integer", "minimum": 1,
                                         "maximum": max(1, config.orchestrator.status_wait_seconds)}},
                 ("task_id", "review_id", "decision", "reason")),
        function("workers_status", "Set wait_seconds=0 for a quick check. When blocked, omit it to wait "
                                   "until completion, attention, a health event or timeout. Reuse idle "
                                   "slots as tasks finish.", {
                     "wait_seconds": {"type": "integer", "minimum": 0,
                                      "maximum": config.orchestrator.status_wait_seconds}}),
        function("interrupt_worker", "Stop only this task and save partial progress. Wait for "
                                     "snapshot_complete before using its task_id as source_task for "
                                     "continuation or splitting.", {
                     "task_id": {"type": "string"}, "reason": {"type": "string", "maxLength": MAX_CONTROL_REASON_CHARS}},
                 ("task_id", "reason")),
        function("inspect_worker", "Check progress or read a relative file (up to 12,000 bytes). A busy "
                                   "sandbox returns progress only. Omit path on finished tasks for the "
                                   "saved file list and changes.", {
                     "task_id": {"type": "string"}, "path": {"type": "string"}}, ("task_id",)),
        function("collect_worker", "Review a finished task. Use integrate for conflict-free changes to the "
                                   "candidate. Resolve conflicts via swarm_exec. Use reference for findings "
                                   "or discard to reject work without copying files. Explorer results use reference or discard; reference returns the full research report. Source-only citations lack verified passages; unverified_findings are leads, not verified facts.", {
                     "task_id": {"type": "string"},
                     "action": {"type": "string", "enum": ["integrate", "reference", "discard"]},
                     "reason": {"type": "string", "description": "Required for reference or discard."}},
                 ("task_id", "action")),
        function("collect_workers", "Review multiple finished tasks together. Use collect_worker when collecting only one task. For explorer reports, distinguish passage-verified citations, source-only citations, and unverified leads.", {
            "task_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                         "description": "Finished task IDs, for example agent1, agent2."},
            "action": {"type": "string", "enum": ["integrate", "reference", "discard"]},
            "reason": {"type": "string", "description": "Required for reference or discard."}
        }, ("task_ids", "action")),
    ]


class WorkerPool(WorkerRuntime):
    def run(self, ctx):
        with active_batch(ctx.cancel_event):
            return self._run(ctx)

    def _run(self, ctx):
        from sandbox.tools import get_manager
        batch_id = uuid.uuid4().hex
        self._condition = threading.Condition()
        self._events = deque(maxlen=MAX_SWARM_EVENTS)
        self._event_sequence = 0
        self._supervision_lock = threading.RLock()
        self._watched_tasks = {}
        self._completed_durations = []
        progress = None
        telemetry = None

        def telemetry_changed():
            # The callback can run before progress is assigned during startup.
            if progress is not None:
                progress.emit()

        telemetry = SwarmTelemetry(ctx, batch_id)
        progress = ProgressReporter(ctx, batch_id, on_event=self._notify, telemetry=telemetry)
        telemetry.on_change = telemetry_changed
        self.telemetry = telemetry
        self.chat.on_change = telemetry.message
        cancel = BatchCancellation(ctx.cancel_event)
        workspaces = None
        self.workspaces = None
        self.cancel, self.progress, self.ctx = cancel, progress, ctx
        self.tasks, self.slots = {}, {}
        self.task_sequence = 0
        self.pool = None
        self.explorer_pool = None
        self.sessions = None
        self._closing = False
        self.integration = None
        self.session_report = {"status": "partial", "result": "", "artifacts": [],
                               "blockers": [], "next_step": ""}
        self.assistant_messages = []
        clients, cleanup_errors = [], []
        clients_lock = threading.Lock()
        self._clients, self._clients_lock = clients, clients_lock
        ended, timed_out = threading.Event(), threading.Event()
        deadline = time.monotonic() + self.config.batch_timeout
        self.deadline = deadline
        cancel.batch_deadline = deadline
        cancel.package_reserve_seconds = min(60.0, self.config.batch_timeout / 4)
        status, error = "partial", None
        shared_ready = False
        internal_drain = False
        context_id = ctx.sandbox_context_id or ctx.chat_id
        if not context_id:
            return {"error": "missing_context", "done": True}

        def monitor():
            supervision_due = time.monotonic()
            heartbeat = time.monotonic() + self.config.heartbeat_interval
            while not ended.wait(WORKER_MONITOR_POLL_SECONDS):
                if time.monotonic() >= supervision_due:
                    # Cached telemetry only: no model request, sandbox read, or
                    # scheduler mutation on the watchdog thread.
                    try:
                        self._scan_health()
                    except Exception:
                        log.exception("Background worker supervision scan failed")
                    supervision_due = time.monotonic() + max(
                        0.05, self.config.orchestrator.supervision_interval)
                if time.monotonic() >= heartbeat:
                    progress.emit()
                    heartbeat = time.monotonic() + self.config.heartbeat_interval
                if time.monotonic() >= deadline:
                    timed_out.set()
                    cancel.set()
                if cancel.is_set():
                    with clients_lock:
                        owned = list(clients)
                    for client in owned:
                        try:
                            client.close()
                        except Exception:
                            log.exception("Could not close shared inference client during cancellation")
                    return

        watcher = threading.Thread(target=monitor, name="orchestrator-watchdog", daemon=True)
        progress.set("orchestrator", "preparing", 0, self.config.orchestrator.max_tasks)
        watcher.start()
        try:
            with ExitStack() as gpu_stack:
                self._gpu_stack = gpu_stack
                try:
                    if cancel.is_set():
                        raise InterruptedError("Worker session cancelled before startup")
                    workspaces = self.workspace_factory(self.manager or get_manager(), context_id, batch_id, cancel)
                    self.workspaces = workspaces
                    self.integration, self.journal = workspaces.fork("orchestrator")
                    self.chat.journal = self.journal
                    self.snapshots = workspaces.root / "dispatch-snapshots"
                    self.snapshots.mkdir(mode=0o700)
                    config = self.config.explorers
                    if config.enabled:
                        self.explorer_pool = ThreadPoolExecutor(max_workers=config.slots, thread_name_prefix="cpu-explorer")
                        for index in range(config.slots):
                            self.slots[f"explorer{index+1}"] = {
                                "client": ExplorerClient(config, index), "task_id": None, "worker_type": EXPLORER}
                    checkpoint(self.journal / "session.json", {
                        "model": self.config.shared_model.alias,
                        "explorer_slots": config.slots if config.enabled else 0,
                        "explorer_context": config.context_size,
                        "task_limit": self.config.orchestrator.max_tasks,
                        "batch_timeout": self.config.batch_timeout})
                    progress.set("orchestrator", "orchestrating", 0, self.config.orchestrator.max_tasks)
                    self._serve_commands()
                    status = self.session_report["status"]
                finally:
                    self._closing = True
                    shared_ready = self.sessions is not None
                    # The coordinator cannot return the GPU lease while worker
                    # commands or model generations are still alive.
                    if self._running():
                        internal_drain = not cancel.is_set()
                        cancel.set()
                    for client in clients:
                        try:
                            client.close()
                        except Exception as exc:
                            cleanup_errors.append(str(exc))
                    if self.pool is not None:
                        self.pool.shutdown(wait=True)
                    if self.explorer_pool is not None:
                        self.explorer_pool.shutdown(wait=True)
                    if workspaces is not None:
                        self._harvest()
                    if cleanup_errors:
                        self.resources._agent_cleanup_failed = True
                        raise RuntimeError("Shared client cleanup failed; restart backend")
        except Exception as exc:
            error = str(exc)[:MAX_SWARM_ERROR_CHARS]
            status = "cancelled" if cancel.is_set() and not cleanup_errors else "failed"
            if not cancel.is_set():
                log.exception("Worker session failed")
        finally:
            ended.set()
            watcher.join()

        if self.resources._agent_cleanup_failed and not cleanup_errors:
            cleanup_errors.append("Shared client requests did not drain; backend/router restart required")

        if timed_out.is_set():
            status = "timed_out"
        elif ctx.cancel_event.is_set() and not cleanup_errors:
            status = "cancelled"
        elif internal_drain and not error:
            status = "partial"
        agents = [item["result"] for item in self.tasks.values() if item.get("result") is not None]
        for item in agents:
            item["model_resident"] = None if item.get("worker_type") == EXPLORER else shared_ready and not bool(cleanup_errors)
            item["client_closed"] = True
            item["done"] = not bool(cleanup_errors)
            if timed_out.is_set() and item["status"] == "cancelled":
                item["stop_reason"] = "batch_timeout"
            item["artifact_directory"] = f"/workspace/agent-results-{batch_id}/" + item["id"]
            if item.get("snapshot_complete") and item.get("worker_type") != EXPLORER:
                item["resume_from"] = {"batch_id": batch_id, "agent_id": item["id"]}
            checkpoint(workspaces.root / item["id"] / "result.json", item)
        result = {"batch_id": batch_id, "mode": "live_swarm", "status": status,
                  "done": not bool(cleanup_errors), "agents": agents,
                  "orchestrator": self.session_report,
                  "budget": {"tasks_used": len(self.tasks), "tasks_limit": self.config.orchestrator.max_tasks},
                  "note": "Review the assembled candidate before adopting it. Original files were not auto-overwritten."}
        result.update(model=self.config.shared_model.alias,
                      model_resident=True if shared_ready and not cleanup_errors else None)
        if error:
            result["message"] = error
        if cleanup_errors:
            result["cleanup_errors"] = cleanup_errors
        try:
            if workspaces is not None and self.integration is not None:
                self._checkpoint_board()
                candidate = {"id": "orchestrator", "status": status,
                    "result": self.session_report["result"],
                    "reported_artifacts": self.session_report["artifacts"],
                    "blockers": list(self.session_report["blockers"]),
                    "next_step": self.session_report["next_step"], "done": result["done"]}
                workspaces.collect("orchestrator", self.integration, candidate, self.assistant_messages)
                if status == "completed" and candidate["status"] != "completed":
                    result["status"] = "partial"
                result["candidate"] = candidate
                result["artifact_root"] = workspaces.publish()
                result["candidate_workspace"] = result["artifact_root"] + "/orchestrator/workspace"
                if candidate.get("snapshot_complete") and all(item.get("snapshot_complete") for item in agents):
                    errors = workspaces.cleanup()
                    if errors:
                        result["sandbox_cleanup_errors"] = errors
                else:
                    result["retained_sessions"] = [session.id for session in workspaces.children]
                checkpoint(workspaces.root / "batch.json", result)
        except Exception as exc:
            log.exception("Orchestrator result publication failed")
            result.update(status="partial" if status == "completed" else status, publication_error=str(exc))
            if workspaces is not None:
                result["retained_sessions"] = [session.id for session in workspaces.children]
        progress.finish("orchestrator", result["status"], len(self.tasks),
                        self.config.orchestrator.max_tasks, done=result["done"])
        progress.finish_batch(result["status"], done=result["done"], summary=(
            "Agent requests drained; shared assistant model stays loaded for final review"
            if result["done"] else None))
        return result

    def _ensure_gpu_workers(self):
        """Acquire shared GPU sessions only when a standard/forked job is requested."""
        if self.sessions is not None:
            return
        with ExitStack() as startup:
            sessions = startup.enter_context(self.resources.shared_agent_batch(
                self.config.shared_model.alias, 2, self.config.shared_model.drain_timeout, self.cancel))
            workers = sessions.workers(self.config.workers, self.config.max_agents)
            if not workers:
                raise RuntimeError("No shared GPU worker slots available")
            attached = {}
            for index, spec in enumerate(workers, 1):
                folder = self.journal / "clients" / f"worker{index}"
                folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                client = self.client_factory(self.config, spec, folder / "client.log",
                                             router_url=self.resources.router_url)
                with self._clients_lock:
                    self._clients.append(client)
                self.progress.set("orchestrator", "attaching worker slots", index-1, len(workers))
                startup.callback(client.close)
                client.attach(self.cancel)
                attached[f"worker{index}"] = {"client": client, "task_id": None}
            self.pool = ThreadPoolExecutor(max_workers=len(workers), thread_name_prefix="shared-worker")
            self.sessions = sessions
            self.slots.update(attached)
            self._gpu_stack.enter_context(startup.pop_all())
            checkpoint(self.journal / "gpu_slots.json", [spec.slot for spec in workers])

    def _running(self):
        return [item["future"] for item in self.tasks.values()
                if item.get("future") is not None and not item["future"].done()]

    def _notify(self, kind, task_id):
        # Worker threads signal a condition; only the coordinator mutates the board.
        with self._condition:
            self._event_sequence += 1
            self._events.append({"id": self._event_sequence, "type": kind, "task_id": task_id})
            self._condition.notify_all()

    def _health(self, item, task_id):
        if item.get("result") is not None or item.get("interrupt_reason"):
            return {"flags": []}
        state = self.progress.snapshot(task_id)
        if state.get("phase") == "waiting_for_approval":
            return {"flags": [], "note": "Waiting for the user's package decision."}
        policy = self.config.orchestrator
        with self._supervision_lock:
            durations = tuple(self._completed_durations)
        reference = median(durations) if durations else None
        # A predictable total-assignment warning, never reset by tokens/tools.
        # The median remains evidence, not a multiplier that postpones review.
        threshold = policy.slow_task_seconds
        flags = []
        if threshold > 0 and state.get("elapsed_seconds", 0) >= threshold:
            flags.append("long_running")
        if policy.no_progress_seconds > 0 and state.get("seconds_since_progress", 0) >= policy.no_progress_seconds:
            flags.append("no_tool_or_report_progress")
        return {"flags": flags, "completed_task_median_seconds": reference,
                "slow_threshold_seconds": threshold,
                "note": "Inspect flagged work; record a reasoned continuation or interrupt safely."}

    def _scan_health(self):
        # _watched_tasks is registered/retired by the coordinator under this
        # lock. Background supervision never iterates the mutable task board.
        with self._supervision_lock:
            now = time.monotonic()
            for task_id, item in self._watched_tasks.items():
                flags = self._health(item, task_id)["flags"]
                review = item.setdefault("supervision", {
                    "pending": False, "review_id": 0, "next_review_at": 0,
                    "last_flags": [], "history": []})
                if not flags or review["pending"]:
                    continue
                new_flags = set(flags) - set(review["last_flags"])
                if not new_flags and now < review["next_review_at"]:
                    continue
                review.update(pending=True, review_id=review["review_id"] + 1,
                              flags=list(flags), last_flags=list(flags),
                              inspection_review_id=None,
                              alerted_elapsed_seconds=self.progress.snapshot(task_id).get("elapsed_seconds", 0))
                self._notify("worker_health", task_id)

    def _supervision_view(self, item):
        with self._supervision_lock:
            review = item.get("supervision")
            if not review:
                return {}
            return {"pending": review["pending"], "review_id": review["review_id"],
                    "flags": list(review.get("flags", [])),
                    "inspected": review.get("inspection_review_id") == review["review_id"],
                    "recheck_in_seconds": round(max(0, review["next_review_at"] - time.monotonic()), 3),
                    "last_decision": deepcopy(review["history"][-1]) if review["history"] else None}

    def _pending_supervision(self):
        with self._supervision_lock:
            return {task_id: {"supervision": self._supervision_view(item),
                    "progress": self.progress.snapshot(task_id), "health": self._health(item, task_id),
                    "assignment": asdict(item["assignment"])}
                    for task_id, item in self._watched_tasks.items()
                    if item.get("supervision", {}).get("pending")
                    and item.get("result") is None and not item.get("interrupt_reason")}

    def _review_worker(self, arguments):
        if set(arguments) - {"task_id", "review_id", "decision", "reason", "recheck_seconds"}:
            raise ValueError("Unknown review_worker arguments")
        task_id = arguments.get("task_id")
        if not isinstance(task_id, str) or task_id not in self.tasks:
            raise ValueError("Unknown task_id")
        reason = arguments.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_CONTROL_REASON_CHARS:
            raise ValueError("Provide a concrete review reason of at most 2000 characters")
        decision = arguments.get("decision")
        if decision not in {"continue", "interrupt"}:
            raise ValueError("Choose continue or interrupt; split only after a safe snapshot")
        self._harvest()
        item = self.tasks[task_id]
        with self._supervision_lock:
            review = item.get("supervision")
            if item.get("result") is not None:
                return {"already_finished": True, "next_step": "Inspect and collect its result."}
            if not review or not review["pending"]:
                raise ValueError("Task has no pending supervision review")
            if type(arguments.get("review_id")) is not int or arguments["review_id"] != review["review_id"]:
                raise ValueError("Stale review_id; inspect the current task again")
            if review.get("inspection_review_id") != review["review_id"]:
                raise ValueError("Call inspect_worker for this review before deciding")
            maximum = max(1, self.config.orchestrator.status_wait_seconds)
            seconds = arguments.get("recheck_seconds", maximum) if decision == "continue" else None
            if decision == "continue" and (type(seconds) is not int or not 1 <= seconds <= maximum):
                raise ValueError(f"recheck_seconds must be between 1 and {maximum}")
            record = {"review_id": review["review_id"], "decision": decision,
                      "reason": reason.strip(), "progress": self.progress.snapshot(task_id),
                      "recheck_seconds": seconds if decision == "continue" else None}
            # Persist before acknowledging the decision. Nothing is silently
            # cleared if writing evidence fails.
            with (self.journal / "supervision.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps({"task_id": task_id, **record}) + "\n")
            review["history"].append(record)
            if decision == "continue":
                review.update(pending=False, next_review_at=time.monotonic() + seconds)
        if decision == "interrupt":
            # Existing cancellation, drain, export and slot-recovery path.
            return self._interrupt({"task_id": task_id, "reason": reason.strip()})
        return {"accepted": True, "task_id": task_id, "decision": decision,
                "recheck_seconds": seconds}

    def _wait_events(self, seconds):
        deadline = None if seconds is None else time.monotonic() + seconds
        while True:
            self._harvest()
            self._scan_health()
            # Compute outside the event lock (supervision -> event lock order).
            pending = bool(self._pending_supervision())
            with self._condition:
                if self._events:
                    events = list(self._events)
                    self._events.clear()
                    with (self.journal / "events.jsonl").open("a", encoding="utf-8") as journal:
                        for event in events:
                            journal.write(json.dumps(event) + "\n")
                    return events, False
                # Consuming an event never acknowledges the review itself.
                if pending:
                    return [], False
                if self._budget()["wrap_up_now"]:
                    return [], True
                if self.cancel.is_set() or not self._running():
                    return [], False
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return [], True
                interval = max(0.05, self.config.orchestrator.supervision_interval)
                self._condition.wait(interval if remaining is None else min(interval, remaining))

    def _interrupt(self, arguments):
        if set(arguments) - {"task_id", "reason"}:
            raise ValueError("Unknown interrupt_worker arguments")
        task_id, reason = arguments.get("task_id"), arguments.get("reason")
        if not isinstance(task_id, str) or task_id not in self.tasks:
            raise ValueError("Unknown task_id")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_CONTROL_REASON_CHARS:
            raise ValueError("Provide an interruption reason of at most 2000 characters")
        self._harvest()
        item = self.tasks[task_id]
        if item.get("result") is None:
            with self._supervision_lock:
                review = item.get("supervision")
                if review and review["pending"] and not (
                        review["history"] and review["history"][-1]["review_id"] == review["review_id"]
                        and review["history"][-1]["decision"] == "interrupt"):
                    record = {"review_id": review["review_id"], "decision": "interrupt",
                              "reason": reason, "progress": self.progress.snapshot(task_id),
                              "recheck_seconds": None}
                    with (self.journal / "supervision.jsonl").open("a", encoding="utf-8") as journal:
                        journal.write(json.dumps({"task_id": task_id, **record}) + "\n")
                    review["history"].append(record)
                item["interrupt_reason"] = reason
                if review:
                    review["pending"] = False
            item["cancel"].set()
            self.chat.close(task_id)
            self.slots[item["worker_id"]]["client"].close()
            wait([item["future"]], timeout=max(0, self.config.orchestrator.interrupt_timeout))
            self._harvest()
        self._checkpoint_board()
        return {"task_id": task_id, "pending": item.get("result") is None,
                "snapshot_complete": bool((item.get("result") or {}).get("snapshot_complete")),
                "result": item.get("result"),
                "next_step": ("Inspect evidence, then delegate a new focused explorer if needed."
                              if item.get("worker_type") == EXPLORER else
                              "Inspect the saved state; delegate smaller remaining tasks with source_task.")}

    def _harvest(self):
        for task_id, item in self.tasks.items():
            future = item.get("future")
            if future is None or item.get("result") is not None or not future.done():
                continue
            try:
                result = future.result()
            except Exception as exc:
                result = {"id": task_id, "status": "failed", "done": True, "iterations": 0,
                          "result": "", "blockers": [str(exc)[:MAX_WORKER_ERROR_CHARS]], "snapshot_complete": False}
            result.update(worker_id=item["worker_id"], disposition=item.get("disposition"),
                          worker_type=item.get("worker_type", STANDARD))
            with self._supervision_lock:
                item["result"] = result
                self._watched_tasks.pop(task_id, None)
                if item.get("supervision"):
                    item["supervision"]["pending"] = False
                    result["supervision_history"] = deepcopy(item["supervision"]["history"])
                if result["status"] == "completed" and result.get("duration_seconds", 0) > 0:
                    self._completed_durations.append(result["duration_seconds"])
            slot = self.slots[item["worker_id"]]
            slot["task_id"] = None
            if item.get("interrupt_reason") and item.get("worker_type") == EXPLORER:
                result["interruption_reason"] = item["interrupt_reason"]
            elif item.get("interrupt_reason"):
                if result["status"] == "cancelled" and not self.cancel.is_set():
                    result.update(status="partial", stop_reason="interrupted",
                                  next_step="Continue or split remaining work from this saved snapshot.")
                result["interruption_reason"] = item["interrupt_reason"]
                # An aborted socket is never reused until the physical slot is
                # observably idle. Failed drain disables this slot, not its siblings.
                slot["unavailable"] = True
                if not self.cancel.is_set() and not self._closing:
                    previous = slot["client"]
                    try:
                        previous.wait_idle(self.cancel, self.config.shared_model.drain_timeout)
                        log_path = self.workspaces.root / task_id / "replacement-client.log"
                        replacement = self.client_factory(self.config, previous.spec, log_path,
                                                          router_url=self.resources.router_url)
                        with self._clients_lock:
                            self._clients.append(replacement)
                        replacement.attach(self.cancel)
                        slot.update(client=replacement, unavailable=False)
                    except Exception as exc:
                        result["slot_recovery_error"] = str(exc)[:MAX_WORKER_ERROR_CHARS]
            elif getattr(slot["client"], "failed", False):
                slot["unavailable"] = True
            self.progress.finish(task_id, result["status"], result.get("iterations", 0),
                                 item["assignment"].iterations, overwrite=True)
            checkpoint(self.workspaces.root / task_id / "result.json", result)

    def _budget(self):
        remaining = max(0, getattr(self, 'deadline', time.monotonic()) - time.monotonic())
        reserve = getattr(self.cancel, 'package_reserve_seconds', 0)
        return {"seconds_remaining": round(remaining, 3), "fallback_reserve_seconds": reserve,
                "wrap_up_now": remaining <= reserve,
                "scope": "whole_batch_including_coordinator_and_all_workers"}

    def _board(self, detailed=False):
        def report(item):
            result = item.get("result")
            if result is None or detailed:
                return result
            return {"status": result["status"], "result": result.get("result", "")[:BOARD_RESULT_CHARS],
                "blockers": [text[:BOARD_BLOCKER_CHARS] for text in result.get("blockers", [])[:BOARD_BLOCKER_COUNT]],
                "verification_status": result.get("verification_status"),
                "stop_reason": result.get("stop_reason"),
                "iterations": result.get("iterations"), "snapshot_complete": result.get("snapshot_complete")}

        return {"peer_messages": self.chat.summary(), "batch_budget": self._budget(), "sessions": self.sessions.status() if self.sessions is not None else {"gpu_lease": "not_acquired", "gpu_slots_configured": min(self.config.max_agents, len(self.config.workers)),
                "note": "Delegate standard/forked work to request available GPU slots."},
            "explorer_slots": {"capacity": self.config.explorers.slots if self.config.explorers.enabled else 0,
                               "busy": sum(slot.get("worker_type") == EXPLORER and bool(slot["task_id"]) for slot in self.slots.values())},
            "waiting_for_approval": [name for name, item in self.tasks.items()
                if item.get("result") is None and self.progress.snapshot(name).get("phase") == "waiting_for_approval"],
            "workers": {name: {"slot": slot["client"].spec.slot,
                    "context_size": slot_context_size(slot),
                    "worker_type": slot.get("worker_type", STANDARD),
                    "state": "unavailable" if slot.get("unavailable") else (
                        "busy" if slot["task_id"] else "idle"), "task_id": slot["task_id"]}
                for name, slot in self.slots.items()},
            "tasks": {task_id: {"worker_id": item["worker_id"],
                "status": item["result"]["status"] if item.get("result") else "running",
                "task": item["assignment"].task if detailed else item["assignment"].task[:BOARD_TASK_CHARS],
                "progress": self.progress.snapshot(task_id), "health": self._health(item, task_id),
                "supervision": self._supervision_view(item),
                "interruption_requested": bool(item.get("interrupt_reason")),
                "disposition": (item.get("disposition") if detailed or not item.get("disposition") else {
                    "action": item["disposition"]["action"], "reason": item["disposition"]["reason"][:BOARD_DISPOSITION_CHARS]}),
                "report": report(item),
                "worker_type": item.get("worker_type", STANDARD),
                "context_size": item.get("context_size", context_size_for(STANDARD))}
                for task_id, item in self.tasks.items()},
            "supervision_required": self._pending_supervision(),
            "tasks_remaining": self.config.orchestrator.max_tasks - len(self.tasks),
            "idle_workers": [name for name, slot in self.slots.items()
                             if slot["task_id"] is None and not slot.get("unavailable")],
            "needs_review": [name for name, item in self.tasks.items()
                             if item.get("result") is not None and item.get("disposition") is None]}

    def _checkpoint_board(self):
        if self.workspaces is not None:
            checkpoint(self.journal / "scheduler.json", self._board(detailed=True))

    def _dispatch(self, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("delegate_worker arguments must be an object")
        if set(arguments) - {"worker_id", "assignment", "source_task", "shared_context", "worker_type"}:
            raise ValueError("Unknown delegate_worker arguments")
        request = dict(arguments)
        request["worker_type"] = normalize_worker_type(request.get("worker_type"))
        return self._dispatch_group([request], request.get("shared_context", ""))["accepted"][0]

    def _dispatch_many(self, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("delegate_workers arguments must be an object")
        items = arguments.get("assignments")
        if (set(arguments) - {"assignments", "shared_context", "worker_type"} or not isinstance(items, list)
                or not 1 <= len(items) <= min(self.config.max_agents, len(self.config.workers)) + (self.config.explorers.slots if self.config.explorers.enabled else 0)):
            raise ValueError("Provide a nonempty assignments list within the configured worker limit")
        batch_type = normalize_worker_type(arguments.get("worker_type"))
        requests = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each assignment must be an object")
            spec = dict(item)
            item_type = normalize_worker_type(spec.pop("worker_type", batch_type))
            requests.append({"worker_id": spec.pop("worker_id", None),
                             "source_task": spec.pop("source_task", None),
                             "worker_type": item_type, "assignment": spec})
        return self._dispatch_group(requests, arguments.get("shared_context", ""))

    def _continuation_record(self, source_task, prior):
        if not prior:
            return None
        return {
            "source_task": source_task, "prior_status": prior["result"].get("status"),
            "prior_result": prior["result"].get("result", "")[:CONTINUATION_RESULT_CHARS],
            "blockers": prior["result"].get("blockers", []),
            "next_step": prior["result"].get("next_step", ""),
            "prior_assignment": asdict(prior["assignment"]),
            "progress": self.progress.snapshot(source_task),
            "instruction": "Continue from these saved files; do not restart completed work."}

    def _check_fork_admission(self, task, parent, brief, continuation=None, *, assignment_index=0):
        messages, tools = worker_initial_prompt(task, parent, continuation=continuation)
        # The worker receives team context and a budget notice at startup. Count
        # the known brief and leave extra margin for template/peer metadata.
        if brief:
            messages.append({"role": "user", "content": "Team update (untrusted evidence): " + brief})
        estimate = estimate_prompt_tokens(messages, tools)
        reserve = generation_reserve(self.config.max_tokens)
        capacity = context_size_for(FORKED)
        needed = estimate + reserve + FORK_ADMISSION_MARGIN_TOKENS
        if needed > capacity:
            raise SwarmAdmissionError("fork_context_capacity_exceeded",
                f"Estimated fork requires {needed} tokens; {FORKED} permits {capacity}. "
                "No worker started. Use a focused standard assignment.",
                worker_type=FORKED, assignment_index=assignment_index, estimated_parent_tokens=estimate_prompt_tokens(parent),
                estimated_prompt_tokens=estimate, generation_reserve=reserve,
                admission_margin=FORK_ADMISSION_MARGIN_TOKENS,
                required_tokens=needed, worker_context_capacity=capacity,
                suggested_worker_type=STANDARD)
        if len(json.dumps(messages).encode()) > self.config.max_transcript_bytes:
            raise SwarmAdmissionError("fork_transcript_limit", "Fork transcript exceeds configured byte limit; "
                                      "use a focused standard assignment.", assignment_index=assignment_index, suggested_worker_type=STANDARD)

    def _dispatch_group(self, requests, brief):
        """Preflight all items, then submit without waiting for generations."""
        self._harvest()
        if not isinstance(brief, str) or len(brief) > MAX_SHARED_CONTEXT_CHARS:
            raise ValueError("shared_context must be text of at most 6000 characters")
        if len(self.tasks) + len(requests) > self.config.orchestrator.max_tasks:
            raise ValueError("Batch exceeds remaining task budget")
        # Preflight every fork before lazy GPU attachment, reservations,
        # task-ID allocation, workspace copies or partial launch of a batch.
        fork_preflight = {}
        for index, request in enumerate(requests):
            if normalize_worker_type(request.get("worker_type")) != FORKED:
                continue
            task = assignment(request.get("assignment"), self.config.max_iterations,
                              self.config.default_iterations)
            if task.research_questions:
                raise ValueError("research_questions belongs to explorer assignments; set worker_type=explorer on the assignment or batch")
            parent = validate_parent_messages(getattr(self, "assistant_messages", []))
            source = request.get("source_task")
            prior = self._finished(source) if source is not None else None
            if prior and (task.resume_from or prior.get("worker_type") == EXPLORER
                          or not prior["result"].get("snapshot_complete")):
                raise ValueError("Source task has no usable saved snapshot or conflicts with resume_from")
            continuation = self._continuation_record(source, prior)
            self._check_fork_admission(task, parent, brief, continuation, assignment_index=index)
            fork_preflight[index] = (parent, continuation)
        def pool_mismatch(name, requested):
            actual = self.slots[name].get("worker_type", STANDARD)
            expected = "explorer" if actual == EXPLORER else "standard or forked (GPU)"
            return ValueError(f"Worker ID belongs to a different slot pool: {name} requires worker_type={expected}; "
                              f"requested {requested}. Set the assignment/batch worker_type appropriately, "
                              "or omit worker_id for automatic placement.")

        # Reject a known CPU slot/type mismatch before lazily attaching GPU sessions.
        for request in requests:
            name = request.get("worker_id")
            requested = normalize_worker_type(request.get("worker_type"))
            if (isinstance(name, str) and name in self.slots
                    and self.slots[name].get("worker_type") == EXPLORER and requested != EXPLORER):
                raise pool_mismatch(name, requested)
        # Actual live sessions start with only the independent CPU descriptors.
        if getattr(self, "_gpu_stack", None) is not None and any(
                normalize_worker_type(r.get("worker_type")) != EXPLORER for r in requests):
            self._ensure_gpu_workers()
        def compatible(name, worker_type):
            return (self.slots[name].get("worker_type") == EXPLORER) == (worker_type == EXPLORER)
        free = [name for name, slot in self.slots.items()
                if slot["task_id"] is None and not slot.get("unavailable")]
        if len(requests) > len(free):
            raise ValueError(f"Only {len(free)} idle workers. Submit fewer assignments.")
        # Explicit IDs are claimed first, as in the original dispatcher.
        chosen = {}
        for index, request in enumerate(requests):
            name = request.get("worker_id")
            if name is not None:
                if name not in free:
                    raise ValueError("Unknown, unavailable, busy or duplicate worker ID")
                if not compatible(name, normalize_worker_type(request.get("worker_type"))):
                    raise pool_mismatch(name, normalize_worker_type(request.get("worker_type")))
                free.remove(name)
                chosen[index] = name
        # Reserve large slots for forked requests before automatic standard
        # requests.  Standard automatic placement otherwise keeps FIFO order.
        order = sorted((i for i in range(len(requests)) if i not in chosen),
                       key=lambda i: normalize_worker_type(requests[i].get("worker_type")) != FORKED)
        for index in order:
            request = requests[index]
            worker_type = normalize_worker_type(request.get("worker_type"))
            required = context_size_for(worker_type)
            eligible = [name for name in free if compatible(name, worker_type) and slot_context_size(self.slots[name]) >= required]
            if not eligible:
                raise ValueError(f"No idle {worker_type} slot has a {required}-token context window")
            if worker_type == FORKED:
                name = min(eligible, key=lambda n: (slot_context_size(self.slots[n]), n))
            else:
                # Prefer an exact 64k slot; do not consume a 128k slot for a
                # standard request when an exact-capacity slot is available.
                name = min(eligible, key=lambda n: (
                    slot_context_size(self.slots[n]) != required,
                    slot_context_size(self.slots[n]), n))
            free.remove(name)
            chosen[index] = name
        plan = []
        for index, request in enumerate(requests):
            name = chosen[index]
            worker_type = normalize_worker_type(request.get("worker_type"))
            required = context_size_for(worker_type)
            slot = self.slots[name]
            if slot_context_size(slot) < required:
                raise ValueError(f"{worker_type} worker requires a {required}-token context window; "
                                 f"slot {name} has {slot_context_size(slot)}")
            task = assignment(request.get("assignment"), self.config.max_iterations,
                              self.config.default_iterations)
            source = request.get("source_task")
            if worker_type == EXPLORER:
                if source is not None or task.resume_from or task.preflight or task.acceptance:
                    raise ValueError("Explorers are read-only: no sandbox checks, resume_from or source_task")
                task = replace(task, iterations=self.config.explorers.max_iterations +
                               self.config.explorers.max_report_attempts)
                if not any(has_tool_access(self.ctx, kind) for kind in ("web", "memory")):
                    raise ValueError("Grant web or memory access before delegating an explorer")
            elif task.research_questions:
                raise ValueError("research_questions belongs to explorer assignments; set worker_type=explorer on the assignment or batch")
            prior = None
            if source is not None:
                if task.resume_from:
                    raise ValueError("Choose source_task or resume_from")
                prior = self._finished(source)
                if prior.get("worker_type") == EXPLORER or not prior["result"].get("snapshot_complete"):
                    raise ValueError("Source task has no complete saved snapshot")
            parent, continuation = fork_preflight.get(index, (None, None))
            options = {"worker_type": worker_type, "context_size": required,
                       "parent_messages": parent, "native_kv_sharing": False, "shared_context": brief,
                       "continuation": continuation}
            plan.append((name, slot, task, source, prior, options))

        accepted = []
        with ExitStack() as leases:
            submits = [None if item[5]["worker_type"] == EXPLORER else
                       leases.enter_context(self.sessions.reserve(item[1]["client"].spec.slot, self.cancel))
                       for item in plan]
            snapshot = self._capture_candidate() if any(item[5]["worker_type"] != EXPLORER for item in plan) else None
            ids = [f"agent{self.task_sequence+i+1}" for i in range(len(plan))]
            self.task_sequence += len(ids)
            self.chat.register({key: item[2].task for key, item in zip(ids, plan) if item[5]["worker_type"] != EXPLORER}, brief)
            for index, (submit, item) in enumerate(zip(submits, plan)):
                try:
                    if self.cancel.is_set():
                        raise InterruptedError("Dispatch cancelled")
                    accepted.append(self._schedule(submit, snapshot, ids[index], *item[:5],
                                                   runtime_options=item[5]))
                except Exception as exc:
                    for unused in ids[index:]:
                        self.chat.close(unused)
                    if not accepted:
                        raise
                    return {"accepted": accepted, "unstarted_indices": list(range(index, len(plan))),
                            "error": "partial_dispatch", "message": str(exc)[:PARTIAL_DISPATCH_ERROR_CHARS]}
        return {"accepted": accepted}

    def _capture_candidate(self):
        current_snapshot = self.snapshots / uuid.uuid4().hex
        current_snapshot.mkdir(mode=0o700)
        with self.workspaces.manager._session_lock(self.integration):
            if self.integration.state != SessionState.READY:
                raise RuntimeError("Coordinator sandbox is not ready")
            self.workspaces.manager.workspaces.validate(self.integration.id, self.integration.workspace)
            copy_snapshot(self.integration.workspace, current_snapshot, self.workspaces.manager.config, self.cancel)
        return current_snapshot, manifest(current_snapshot)

    def _schedule(self, submit, snapshot, task_id, worker_id, slot, task, source_task, prior,
                  runtime_options=None):
        runtime_options = runtime_options or {"worker_type": STANDARD,
                                              "context_size": context_size_for(STANDARD)}
        if runtime_options.get("worker_type") == EXPLORER:
            return self._schedule_explorer(task_id, worker_id, slot, task, runtime_options)
        current_snapshot, current = snapshot
        source = self.workspaces.root / source_task / "workspace" if prior else (
            None if task.resume_from else current_snapshot)
        session, journal = self.workspaces.fork(task_id, task.resume_from, source=source,
            source_manifest=current if source is current_snapshot else None)
        merge_base = self.workspaces.baselines.get(task_id, current)
        if prior:
            merge_base = dict(prior["merge_base"])
        if task.resume_from:
            # A resumed branch must merge relative to its own saved starting
            # files; newer candidate changes must still trigger merge conflicts.
            previous = self.workspaces.root.parent / task.resume_from["batch_id"] / task.resume_from["agent_id"]
            self.workspaces.baselines[task_id] = manifest(previous / "workspace")
            stored_base = previous / "merge_base.json"
            merge_base = json.loads(stored_base.read_text()) if stored_base.is_file() else manifest(previous.parent / "original")
        if prior or task.resume_from:
            inherited = self.workspaces.baselines[task_id]
            # Carry unintegrated edits from a continued branch. For files that
            # are already identical in the candidate, fast-forward from that
            # inherited state; unrelated candidate edits still conflict.
            merge_base = dict(merge_base)
            for path in merge_base.keys() | inherited.keys():
                if current.get(path) == inherited.get(path):
                    if path in inherited:
                        merge_base[path] = inherited[path]
                    else:
                        merge_base.pop(path, None)
        if prior:
            continuation = runtime_options.get("continuation")
            if continuation is None:
                continuation = self._continuation_record(source_task, prior)
            checkpoint(journal / "continuation.json", continuation)
        checkpoint(journal / "assignment.json", asdict(task))
        checkpoint(journal / "merge_base.json", merge_base)
        slot["task_id"] = task_id
        entry = {"worker_id": worker_id, "session": session, "result": None,
                 "disposition": None, "future": None, "assignment": task, "merge_base": merge_base,
                 "cancel": BatchCancellation(self.cancel), "health_version": None,
                 "worker_type": runtime_options.get("worker_type", STANDARD),
                 "context_size": runtime_options.get("context_size", context_size_for(STANDARD)),
                 "parent_message_count": len(runtime_options.get("parent_messages") or [])}
        self.tasks[task_id] = entry
        self.progress.set(task_id, "queued", 0, task.iterations, worker_type=entry["worker_type"])
        with self._supervision_lock:
            self._watched_tasks[task_id] = entry
        try:
            entry["future"] = submit(self.pool, self._run_worker, self.ctx, entry["cancel"],
                self.workspaces, task_id, task, session, journal, slot["client"], self.progress,
                runtime_options)
        except BaseException:
            with self._supervision_lock:
                self._watched_tasks.pop(task_id, None)
            self.tasks.pop(task_id)
            slot["task_id"] = None
            raise
        entry["future"].add_done_callback(lambda future: self.chat.close(task_id))
        entry["future"].add_done_callback(lambda future: self._notify("worker_done", task_id))
        return {"accepted": True, "task_id": task_id, "worker_id": worker_id, "iterations": task.iterations,
                "worker_type": entry["worker_type"], "context_size": entry["context_size"],
                "source": source_task or ("resume_from" if task.resume_from else "integrated_candidate")}

    def _schedule_explorer(self, task_id, worker_id, slot, task, options):
        journal = self.workspaces.root / task_id
        journal.mkdir(mode=0o700)
        checkpoint(journal / "assignment.json", asdict(task))
        slot["task_id"] = task_id
        entry = {"worker_id": worker_id, "session": None, "result": None, "disposition": None,
                 "future": None, "assignment": task, "merge_base": {},
                 "cancel": BatchCancellation(self.cancel), "health_version": None,
                 "worker_type": EXPLORER, "context_size": context_size_for(EXPLORER),
                 "parent_message_count": 0}
        self.tasks[task_id] = entry
        self.progress.set(task_id, "queued", 0, task.iterations, worker_type=entry["worker_type"],
                          budget=explorer_budget(self.config.explorers))
        with self._supervision_lock:
            self._watched_tasks[task_id] = entry
        try:
            entry["future"] = self.explorer_pool.submit(run_explorer, self.controller,
                self.ctx, entry["cancel"], task_id, task, journal, slot["client"],
                self.progress, self.config.explorers, options.get("shared_context", ""))
        except BaseException:
            with self._supervision_lock:
                self._watched_tasks.pop(task_id, None)
            self.tasks.pop(task_id)
            slot["task_id"] = None
            raise
        entry["future"].add_done_callback(lambda future: self._notify("worker_done", task_id))
        return {"accepted": True, "task_id": task_id, "worker_id": worker_id,
                "worker_type": EXPLORER, "context_size": context_size_for(EXPLORER),
                "iterations": task.iterations, "budget": explorer_budget(self.config.explorers),
                "source": "read_only_retrieval"}

    def _finished(self, task_id):
        if not isinstance(task_id, str) or task_id not in self.tasks:
            raise ValueError("Unknown task_id")
        self._harvest()
        item = self.tasks[task_id]
        if item.get("result") is None:
            raise ValueError("Task is still running; use workers_status")
        item["status_seen"] = True
        return item

    def _inspect(self, arguments):
        if set(arguments) - {"task_id", "path"}:
            raise ValueError("Unknown inspect_worker arguments")
        task_id = arguments.get("task_id")
        if not isinstance(task_id, str) or task_id not in self.tasks:
            raise ValueError("Unknown task_id")
        self._harvest()
        item = self.tasks[task_id]
        if item.get("worker_type") == EXPLORER:
            if arguments.get("path") is not None:
                raise ValueError("Explorers have no workspace; inspect a journal instead")
            if item.get("result") is None:
                with self._supervision_lock:
                    review = item.get("supervision")
                    if review and review["pending"]:
                        review["inspection_review_id"] = review["review_id"]
            else:
                item["status_seen"] = True
            return {"task_id": task_id, "running": item.get("result") is None,
                    "result": item.get("result"), "files": [],
                    "assignment": asdict(item["assignment"]),
                    "progress": self.progress.snapshot(task_id),
                    "health": self._health(item, task_id),
                    "supervision": self._supervision_view(item)}
        if item.get("result") is None:
            with self._supervision_lock:
                review = item.get("supervision")
                if review and review["pending"]:
                    review["inspection_review_id"] = review["review_id"]
            view = {"task_id": task_id, "running": True,
                    "supervision": self._supervision_view(item),
                    "progress": self.progress.snapshot(task_id), "health": self._health(item, task_id),
                    "assignment": asdict(item["assignment"])}
            if arguments.get("path") is not None:
                from swarm.agent_workspace import live_preview
                view.update(live_preview(self.workspaces.manager, item["session"], arguments["path"], self.cancel))
            return view
        item["status_seen"] = True
        if not item["result"].get("snapshot_complete"):
            raise ValueError("Task has no complete safe snapshot")
        folder = self.workspaces.root / task_id
        source = folder / "workspace"
        if arguments.get("path") is None:
            return {"result": item["result"], "files": list(manifest(source)),
                    "assignment": asdict(item["assignment"]), "progress": self.progress.snapshot(task_id),
                    "changes": json.loads((folder / "changes.json").read_text())}
        path = workspace_path(arguments["path"])
        # Only backend-created immutable snapshots are read on the host.
        with (source / path).open("rb") as stream:
            data = stream.read(MAX_INSPECT_BYTES + 1)
        return {"task_id": task_id, "path": path, "content": data[:MAX_INSPECT_BYTES].decode("utf-8", "replace"),
                "truncated": len(data) > MAX_INSPECT_BYTES}

    def _collect(self, arguments):
        if set(arguments) - {"task_id", "action", "reason"}:
            raise ValueError("Unknown collect_worker arguments")
        task_id, action = arguments.get("task_id"), arguments.get("action")
        item = self._finished(task_id)
        if action not in {"integrate", "reference", "discard"}:
            raise ValueError("Choose integrate, reference, or discard")
        reason = arguments.get("reason", "")
        if not isinstance(reason, str) or len(reason) > MAX_REVIEW_REASON_CHARS:
            raise ValueError("reason must be a string of at most 4000 characters")
        if action != "integrate" and not reason.strip():
            raise ValueError("Explain why this task is used as a reference or discarded")
        explorer = item.get("worker_type") == EXPLORER
        if explorer and action == "integrate":
            raise ValueError("Explorers have no workspace changes; collect as reference or discard")
        if item.get("disposition") is not None:
            return {"already_reviewed": True, "disposition": item["disposition"],
                    **({"report": item["result"]} if explorer and item["disposition"]["action"] == "reference" else {})}
        value = {"report": item["result"]} if explorer and action == "reference" else {}
        if action == "integrate":
            if not item["result"].get("snapshot_complete"):
                raise ValueError("Cannot integrate an incomplete snapshot")
            with resource_monitor.measure("worker.integration_s", identity=resource_monitor.identity(self.config.shared_model.alias, getattr(self.resources, "router", None))):
                value = merge_snapshot(self.workspaces.manager, self.integration,
                    item["merge_base"], self.workspaces.root / task_id / "workspace", self.cancel)
            if not value["integrated"]:
                return value
            chat, logical_task = cache_scope(getattr(self, "ctx", None))
            parent = getattr(self.workspaces, "parent", None)
            if parent is not None:
                cache_safely(task_cache.append, chat, logical_task, parent.id, "modified_files",
                             {"candidate_only": True, "worker": task_id,
                              "changed_files": value.get("changed_files", [])[:32],
                              "note": "Integrated into swarm candidate, not yet applied to parent."},
                             source="collect_worker", historical=True)
        item["disposition"] = {"action": action, "reason": reason}
        item["result"]["disposition"] = item["disposition"]
        checkpoint(self.workspaces.root / task_id / "result.json", item["result"])
        self._checkpoint_board()
        return {"reviewed": True, "task_id": task_id, "disposition": item["disposition"], **value}

    def _collect_many(self, arguments):
        if set(arguments) - {"task_ids", "action", "reason"}:
            raise ValueError("Unknown collect_workers arguments")
        task_ids = arguments.get("task_ids")
        if (not isinstance(task_ids, list) or not task_ids or
                any(not isinstance(task_id, str) or not task_id for task_id in task_ids)):
            raise ValueError("task_ids must be a nonempty array of task ID strings")
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("task_ids must not contain duplicates")
        results = []
        for index, task_id in enumerate(task_ids):
            try:
                result = self._collect({"task_id": task_id, "action": arguments.get("action"),
                                        "reason": arguments.get("reason", "")})
                results.append({"task_id": task_id, **result})
            except Exception as exc:
                results.append({"task_id": task_id, "error": str(exc)[:MAX_SWARM_ERROR_CHARS]})
                # Stop later integrations after a failure so the candidate is not
                # changed by requests following the failed operation.
                if arguments.get("action") == "integrate":
                    results.extend({"task_id": remaining, "skipped": True}
                                   for remaining in task_ids[index + 1:])
                    break
        return {"results": results}

    def _status(self, arguments):
        if set(arguments) - {"wait_seconds"}:
            raise ValueError("Unknown workers_status arguments")
        seconds = arguments.get("wait_seconds", self.config.orchestrator.status_wait_seconds)
        if type(seconds) is not int or not 0 <= seconds <= self.config.orchestrator.status_wait_seconds:
            raise ValueError("wait_seconds must be between 0 and orchestrator.status_wait_seconds")
        self._harvest()
        self.progress.set("orchestrator", "waiting for worker events", len(self.tasks),
                          self.config.orchestrator.max_tasks)
        if self._pending_supervision():
            return {**self._board(), "events": [], "wait_timed_out": False,
                    "next_action": "Inspect each flagged task; call review_worker or interrupt_worker."}
        unreported = any(item.get("result") is not None and not item.get("status_seen")
                         for item in self.tasks.values())
        events, timed_out = self._wait_events(0 if unreported else seconds)
        self._harvest()
        for item in self.tasks.values():
            if item.get("result") is not None:
                item["status_seen"] = True
        self._checkpoint_board()
        board = self._board()
        return {**board, "events": events, "wait_timed_out": timed_out,
                "next_action": ("Inspect and collect completed results; reassign idle workers if useful work remains."
                                if board["needs_review"] else
                                "Inspect any health/attention alert before deciding to interrupt or continue.")}
