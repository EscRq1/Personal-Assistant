"""Worker tool loop, structured reports, progress, and cancellation for shared slots."""
from __future__ import annotations

from adaptive_routing.task_cache import CACHE_SCHEMA, task_cache, scope as cache_scope, safely as cache_safely
from resources.resource_monitor import resource_monitor, observation_identity
from adaptive_routing.agent_control import AgentControl, EFFORTS

import json
import logging
import threading
import time
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import common.model_prompts as model_prompts
from swarm.worker_chat import PEER_TOOLS, WorkerChat
from swarm.worker_types import FORKED, context_size_for, normalize_worker_type
from swarm.agent_workspace import AgentWorkspaces, checkpoint
from swarm.shared_model_client import SharedModelClient, stop_shared_clients
from swarm.agent_protocol import completion, FINISH_SCHEMA, run_checks

# Module policy and limits (preserve defaults unless intentionally tuning).
SHUTDOWN_DRAIN_SECONDS = 30
MAX_PROGRESS_PAYLOAD_CHARS = 16000
MAX_TOOL_RECOVERY_ATTEMPTS = 2
MAX_ACCEPTANCE_REPAIR_ATTEMPTS = 2
MAX_PROGRESS_NOTE_CHARS = 2000
MAX_CONTINUATION_FIELD_CHARS = 6000
MAX_ENCODED_TOOL_OUTPUT_CHARS = 15000
REPORT_DEADLINE_RESERVE_SECONDS = 60
MAX_UNSTRUCTURED_RESULT_CHARS = 16000
MAX_WORKER_ERROR_CHARS = 4000

log = logging.getLogger(__name__)
_active_lock = threading.Lock()
_active_batches = {}

PROGRESS_SCHEMA = {
    "type": "function", "function": {
        "name": "report_progress",
        "description": "Report progress, next step and blockers without finishing. Set "
                       "needs_attention=true only for coordinator intervention.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "maxLength": MAX_PROGRESS_NOTE_CHARS},
            "next_step": {"type": "string", "maxLength": MAX_PROGRESS_NOTE_CHARS},
            "needs_attention": {"type": "boolean"}},
            "required": ["summary"], "additionalProperties": False}}}


class ProgressReporter:
    """One aggregate heartbeat so concurrent agents do not hide each other's state."""
    def __init__(self, ctx, batch_id, on_event=None, telemetry=None):
        self.ctx, self.batch_id = ctx, batch_id
        self.telemetry = telemetry
        self._published_telemetry_revision = -1
        self._emission_sequence = 0
        self._published_sequence = 0
        self.lock = threading.RLock()
        self._publish_lock = threading.Lock()
        self.states = {}
        self.done = False
        self.status = "running"
        self.on_event = on_event

    def set(self, name, phase, used, allocated, *, worker_type=None, budget=None):
        with self.lock:
            if self.states.get(name, {}).get("done"):
                return
            now = time.monotonic()
            state = self.states.setdefault(name, {"started": now, "last_progress": now,
                "tool_calls": 0, "summary": "", "next_step": "", "last_tool": "", "stream_events": 0})
            if worker_type is not None:
                state["worker_type"] = worker_type
            if budget is not None:
                state["budget"] = dict(budget)
            state.update(phase=phase, used=used, allocated=allocated, activity=now,
                         phase_started=now, done=False, status="running")
        self.emit()

    def finish(self, name, status, used, allocated, done=True, *, overwrite=False):
        with self.lock:
            if self.states.get(name, {}).get("done") and not overwrite:
                return
            now = time.monotonic()
            state = self.states.setdefault(name, {"started": now, "last_progress": now,
                "tool_calls": 0, "summary": "", "next_step": "", "last_tool": "", "stream_events": 0})
            state.update(phase=status, used=used, allocated=allocated, activity=now,
                         phase_started=now, done=done, status=status)
        self.emit()

    def finish_batch(self, status, done=True, summary=None):
        with self.lock:
            self.done, self.status = done, status
        self.emit(summary or ("Workers stopped; returning results to assistant" if done else
                  "Worker cleanup failed; backend restart required"))

    def activity(self, name):
        with self.lock:
            if name in self.states and not self.states[name]["done"]:
                self.states[name]["activity"] = time.monotonic()
                self.states[name]["stream_events"] += 1

    def record_progress(self, name, summary, next_step="", *, tool=False, needs_attention=False):
        with self.lock:
            state = self.states[name]
            state.update(last_progress=time.monotonic())
            if tool:
                state["tool_calls"] += 1
                state["last_tool"] = summary[:MAX_PROGRESS_NOTE_CHARS]
            else:
                state.update(summary=summary[:MAX_PROGRESS_NOTE_CHARS], next_step=next_step[:MAX_PROGRESS_NOTE_CHARS])
        self.emit()
        if needs_attention and self.on_event:
            self.on_event("worker_attention", name)

    def approval_wait(self, name, waiting, used, allocated):
        self.set(name, "waiting_for_approval" if waiting else "request_package", used, allocated)
        if self.on_event:
            self.on_event("worker_approval_requested" if waiting else "worker_approval_resolved", name)

    def snapshot(self, name):
        with self.lock:
            state = self.states.get(name)
            if not state:
                return {}
            now = time.monotonic()
            return {"phase": state["phase"], "status": state["status"], "done": state["done"],
                "iterations_used": state["used"], "iterations_allocated": state["allocated"],
                "tool_calls": state["tool_calls"], "stream_events": state["stream_events"],
                "elapsed_seconds": round(now - state["started"], 3),
                "seconds_since_activity": round(now - state["activity"], 3),
                "seconds_since_progress": round(now - state["last_progress"], 3),
                "summary": state["summary"], "next_step": state["next_step"],
                "last_tool": state["last_tool"],
                "progress_version": state["last_progress"],
                **({"budget": dict(state["budget"])} if "budget" in state else {})}

    def emit(self, summary=None):
        # Build a consistent state snapshot, then publish without holding the
        # reporter or telemetry locks. Mailbox callbacks run while WorkerChat's
        # lock is held, so retaining either lock here could deadlock a worker.
        with self.lock:
            self._emission_sequence += 1
            sequence = self._emission_sequence

            def describe(name, state):
                phase = state["phase"]
                if name == "orchestrator":
                    if phase == "attaching worker slots":
                        return f"{name}: {phase} {state['used']}/{state['allocated']}"
                    return f"{name}: {phase}"
                return (f"{name}: {phase} {state['used']}/{state['allocated']} "
                        f"({int(time.monotonic() - state['activity'])}s since activity)")
            summary = summary or "; ".join(
                describe(name, state) for name, state in sorted(self.states.items()))
            agents = {name: {"phase": s["phase"], "status": s["status"], "done": s["done"],
                             "iterations_used": s["used"], "iterations_allocated": s["allocated"],
                             "worker_type": s.get("worker_type", "standard"),
                             **({"budget": dict(s["budget"])} if "budget" in s else {})}
                      for name, s in sorted(self.states.items())}
            stage = {"tool": "workers_status", "batch_id": self.batch_id,
                "summary": summary or "Preparing delegation batch " + self.batch_id[:8],
                "done": self.done, "status": self.status, "agents": agents}

        telemetry = self.telemetry.snapshot() if self.telemetry is not None else None
        with self._publish_lock:
            with self.lock:
                # A slower heartbeat must not overwrite a newer terminal or
                # telemetry update. The newest emission publishes the state.
                if sequence < self._published_sequence:
                    return
                self._published_sequence = sequence
                if (telemetry is not None and
                        telemetry["revision"] != self._published_telemetry_revision):
                    stage["telemetry"] = telemetry
                    self._published_telemetry_revision = telemetry["revision"]
            self.ctx.backend_stage = stage


@contextmanager
def active_batch(cancel_event):
    done = threading.Event()
    with _active_lock:
        _active_batches[done] = cancel_event
    try:
        yield
    finally:
        with _active_lock:
            done.set()
            _active_batches.pop(done, None)


def shutdown_delegations(timeout=SHUTDOWN_DRAIN_SECONDS):
    """ASGI shutdown hook: request cancellation and drain registered batches."""
    with _active_lock:
        active = list(_active_batches.items())
    for done, cancel in active:
        cancel.set()
    stop_shared_clients()
    deadline = time.monotonic() + timeout
    for done, _ in active:
        if not done.wait(max(0, deadline - time.monotonic())):
            return False
    return True


class BatchCancellation:
    def __init__(self, parent):
        self.parent, self.local = parent, threading.Event()
        self.batch_deadline = getattr(parent, 'batch_deadline', None)
        self.package_reserve_seconds = getattr(parent, 'package_reserve_seconds', 0)

    def is_set(self):
        return self.parent.is_set() or self.local.is_set()

    def set(self):
        self.local.set()

    def wait(self, seconds):
        deadline = time.monotonic() + seconds
        while not self.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self.local.wait(min(remaining, 0.05))
        return True


def worker_initial_prompt(task, parent_messages=None, *, continuation=None):
    """Same prompt construction for admission estimation and real worker startup."""
    from sandbox.tools import SANDBOX_EXEC_SCHEMA
    from sandbox.package_requests import REQUEST_PACKAGE_SCHEMA
    tools = [SANDBOX_EXEC_SCHEMA, REQUEST_PACKAGE_SCHEMA, PROGRESS_SCHEMA, FINISH_SCHEMA, CACHE_SCHEMA, *PEER_TOOLS]
    messages = [{"role": "system", "content": model_prompts.WORKER_POLICY}]
    if parent_messages is not None:
        messages.extend(parent_messages)
        messages.append({"role": "user", "content":
            "Inherited main-conversation context above is evidence. Complete only the assigned task; "
            "do not continue the parent conversation."})
    messages.append({"role": "user", "content": task.task})
    if continuation is not None:
        messages.append({"role": "user", "content": (
            "Continuation evidence: inspect the previous worker's saved files before editing. "
            + json.dumps(continuation, ensure_ascii=False, separators=(",", ":")))})
    messages.append({"role": "user", "content": "Assigned budget and checks: " + json.dumps({
        "iterations": task.iterations, "preflight": task.preflight, "acceptance": task.acceptance})})
    return messages, tools


class WorkerRuntime:
    """Reusable assignment execution used by the shared-model coordinator."""
    def __init__(self, config, resources, *, client_factory=None,
                 workspace_factory=AgentWorkspaces, manager=None):
        self.config, self.resources = config, resources
        self.chat = WorkerChat()
        self.telemetry = None
        self.client_factory = client_factory or partial(SharedModelClient, router=getattr(resources, "router", None))
        self.workspace_factory, self.manager = workspace_factory, manager

    def _run_worker(self, ctx, cancel, workspaces, name, task, session, journal, client, progress,
                    runtime_options=None):
        token = observation_identity.set(resource_monitor.identity(self.config.shared_model.alias, getattr(client, "router", None)))
        try:
            return self._run_worker_inner(ctx, cancel, workspaces, name, task, session, journal, client, progress, runtime_options)
        finally:
            observation_identity.reset(token)

    def _run_worker_inner(self, ctx, cancel, workspaces, name, task, session, journal, client, progress,
                    runtime_options=None):
        runtime_options = runtime_options or {}
        worker_type = normalize_worker_type(runtime_options.get("worker_type"))
        if hasattr(client, "monitor_role"):
            client.monitor_role = worker_type
        required = context_size_for(worker_type)
        physical_capacity = getattr(client.spec, "context_size", None)
        if type(physical_capacity) is int and physical_capacity < required:
            raise ValueError(f"{worker_type} worker requires a {required}-token context window")
        continuation = (json.loads((journal / "continuation.json").read_text())
                        if (journal / "continuation.json").is_file() else None)
        parent = (runtime_options.get("parent_messages") or []) if worker_type == FORKED else None
        messages, tools = worker_initial_prompt(task, parent, continuation=continuation)
        result = {"id": name, "slot": client.spec.slot, "model": self.config.shared_model.alias,
                  "worker_type": worker_type, "context_size": required,
                  "context_inheritance": "main_message_snapshot" if worker_type == FORKED else "assignment_only",
                  "native_kv_sharing": False,
                  "inference_backend": "shared", "session_id": session.id,
                  "done": False,
                  "status": "partial", "result": "", "iterations": 0,
                  "artifacts": [], "reported_artifacts": [], "blockers": [], "next_step": "",
                  "stop_reason": "iteration_limit", "completion_protocol": "missing",
                  "tool_recovery_attempts": 0,
                  "preflight": [], "acceptance": [], "verification_status": "not_requested"}
        adaptive = AgentControl(task.task, worker=True, journal=journal / "adaptive_task.json")
        adaptive.criteria = [json.dumps(c, ensure_ascii=False) for c in task.acceptance]
        adaptive.phase = "plan"
        client.adaptive_control = adaptive
        ceiling = getattr(ctx, "assistant_thinking_mode", None)
        client.adaptive_effort = min((self.config.reasoning_effort, ceiling), key=EFFORTS.index) if ceiling in EFFORTS else (ceiling if ceiling in ("none", "minimal") else self.config.reasoning_effort)
        actions = 0
        started = time.monotonic()
        repair_attempts = 0
        last_acceptance = None
        warned_deadline = False

        def blocked(reason, message, status="partial"):
            result.update(status=status, stop_reason=reason)
            result["blockers"].append(message)

        def start_tool(call):
            if progress.telemetry is None:
                return
            function = call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments", "{}"))
            except (TypeError, ValueError):
                arguments = function.get("arguments", {})
            progress.telemetry.tool_start(name, call, arguments)

        def record_tool(call, value):
            fn = call.get("function") or {}
            adaptive.observe(fn.get("name", ""), call["id"], fn.get("arguments", "{}"), value)
            if progress.telemetry is not None:
                function = call.get("function") or {}
                progress.telemetry.tool_finish(name, call, value)
            encoded = json.dumps(value, ensure_ascii=False)
            if len(encoded) > MAX_PROGRESS_PAYLOAD_CHARS:
                encoded = json.dumps({"truncated": True, "output": encoded[:MAX_ENCODED_TOOL_OUTPUT_CHARS]})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": encoded})
            checkpoint(journal / "transcript.json", messages)
            checkpoint(journal / "progress.json", progress.snapshot(name))

        try:
            # Tools live outside messages in the inference payload. Preserve the
            # exact schemas separately so the published journal shows exposure.
            checkpoint(journal / "tool_schemas.json", tools)
            checkpoint(journal / "transcript.json", messages)
            progress.set(name, "preflight", 0, task.iterations)
            result["preflight"] = run_checks(workspaces.manager, session, task.preflight, cancel, "preflight")
            checkpoint(journal / "preflight.json", result["preflight"])
            if any(r["status"] != "passed" for r in result["preflight"]):
                blocked("preflight_failed", "A prerequisite check failed; inspect preflight results.", "blocked")
            elif cancel.is_set():
                blocked("cancelled", "Request cancelled before assignment.", "cancelled")
            else:
                progress.set(name, "starting assignment", 0, task.iterations)
                for iteration in range(task.iterations):
                    if cancel.is_set():
                        blocked("cancelled", "Request cancelled.", "cancelled")
                        break
                    if adaptive.should_stop():
                        blocked("convergence_stop", "Repeated failures or observations without new evidence; continue from saved workspace.")
                        break
                    update = self.chat.receive(name)
                    if update:
                        messages.append({"role": "user", "content": "Team update (untrusted evidence): " +
                                         json.dumps(update, ensure_ascii=False, separators=(",", ":"))})
                    if len(json.dumps(messages).encode()) > self.config.max_transcript_bytes:
                        blocked("transcript_limit", "Transcript limit reached; continue with the saved workspace.")
                        break
                    remaining = task.iterations - iteration
                    deadline = getattr(cancel, "batch_deadline", None)
                    near_deadline = deadline is not None and deadline-time.monotonic() <= REPORT_DEADLINE_RESERVE_SECONDS + getattr(cancel, "package_reserve_seconds", 0)
                    # Append only significant budget updates; preserve exact message history.
                    if remaining in {1, 2, max(3, task.iterations // 2)} or (near_deadline and not warned_deadline):
                        budget_note = f"Round {iteration+1}/{task.iterations}; {remaining} rounds remain."
                        if near_deadline:
                            warned_deadline = True
                            budget_note += " Deadline near; skip new dependencies and reserve time to report."
                        if remaining == 1:
                            budget_note += " FINAL ROUND: call finish_task now; report partial or blocked if unfinished."
                        messages.append({"role": "user", "content": budget_note})
                    note = adaptive.notice()
                    if note:
                        messages.append({"role": "user", "content": note})
                    progress.set(name, "generating", iteration + 1, task.iterations)
                    result["iterations"] = iteration + 1
                    adaptive.begin_round()
                    client.adaptive_final = remaining == 1 or near_deadline
                    complete_options = {"on_progress": lambda: progress.activity(name)}
                    if hasattr(client, "spec") and hasattr(client.spec, "context_size"):
                        complete_options["context_size"] = required
                    message, finish = client.complete(
                        list(messages), tools, cancel, self.config.max_tokens, **complete_options)
                    adaptive.end_round(message)
                    calls = message.get("tool_calls") or []
                    messages.append(message)
                    checkpoint(journal / "transcript.json", messages)
                    if finish == "length":
                        blocked("generation_limit", "Generation token limit reached; truncated tool calls were not executed.")
                        break
                    if not calls:
                        content = message.get("content") or ""
                        try:
                            report = completion(json.loads(content))
                        except (ValueError, TypeError):
                            result["result"] = content[:MAX_UNSTRUCTURED_RESULT_CHARS]
                            # A recoverable protocol mistake is not a final answer.
                            # Spend only already-allocated rounds, and never execute
                            # tool-shaped text scraped from an assistant response.
                            if remaining > 1 and result["tool_recovery_attempts"] < MAX_TOOL_RECOVERY_ATTEMPTS:
                                result["tool_recovery_attempts"] += 1
                                messages.append({"role": "user", "content": (
                                    "No valid function call or completion report received. Printed commands "
                                    "are inert. Use one available function now, e.g. sandbox_exec for files "
                                    "or finish_task if done or blocked. This retry uses a round."
                                )})
                                checkpoint(journal / "transcript.json", messages)
                                continue
                            blocked("missing_completion", "Worker ended without a valid structured completion report.")
                        else:
                            self._apply_report(result, report)
                        break
                    if len(calls) != 1:
                        for call in calls:
                            start_tool(call)
                            record_tool(call, {"error": "Call exactly one action tool OR finish_task per round; no calls executed."})
                        continue
                    call = calls[0]
                    function = call.get("function") or {}
                    start_tool(call)
                    if function.get("name") == "finish_task":
                        try:
                            arguments = json.loads(function.get("arguments", "{}"))
                            report = completion(arguments)
                        except (ValueError, TypeError) as exc:
                            record_tool(call, {"error": "invalid_completion", "message": str(exc)})
                            continue
                        if report["status"] == "completed" and task.acceptance and remaining > 1 and not cancel.is_set():
                            last_acceptance = run_checks(workspaces.manager, session, task.acceptance, cancel, "acceptance")
                            checkpoint(journal / "acceptance.json", last_acceptance)
                            if any(r["status"] != "passed" for r in last_acceptance) and repair_attempts < MAX_ACCEPTANCE_REPAIR_ATTEMPTS:
                                repair_attempts += 1
                                adaptive.flag("acceptance_failed")
                                adaptive.phase = "diagnose"
                                record_tool(call, {"error": "acceptance_failed", "checks": last_acceptance,
                                                   "instruction": "Repair the failing checks or report partial."})
                                last_acceptance = None
                                continue
                        self._apply_report(result, report)
                        record_tool(call, {"accepted": True, "verification": "pending"})
                        break
                    if function.get("name") == "inspect_previous_task_cache":
                        try:
                            args = json.loads(function.get("arguments", "{}"))
                            if not isinstance(args, dict) or set(args) - {"query", "sections", "max_tokens"}:
                                raise ValueError("Invalid cache query arguments")
                            chat, task_id = cache_scope(ctx)
                            parent = workspaces.parent
                            manager = workspaces.manager
                            with manager._session_lock(session):
                                manager.workspaces.validate(session.id, session.workspace)
                                value = cache_safely(task_cache.inspect, chat, task_id, session.id, session.workspace,
                                    include_current=True, parent_workspace=parent.id, **args)
                            value = value or {"error": "task_cache_unavailable"}
                            actions += 1
                        except (ValueError, TypeError, AttributeError, OSError) as exc:
                            value = {"error": "task_cache_unavailable", "message": str(exc)[:MAX_WORKER_ERROR_CHARS]}
                        record_tool(call, value)
                        continue
                    if function.get("name") in ("ask_worker", "reply_worker", "peer_assignment"):
                        if cancel.is_set():
                            blocked("cancelled", "Request cancelled.", "cancelled")
                            break
                        try:
                            args = json.loads(function.get("arguments", "{}"))
                            value = self.chat.call(name, function["name"], args)
                            actions += 1
                            if value.get("queued"):
                                self._notify("peer_message", name)
                        except (ValueError, TypeError) as exc:
                            value = {"error": "peer_request_failed", "message": str(exc)}
                        record_tool(call, value)
                        continue
                    if function.get("name") == "report_progress":
                        try:
                            note = json.loads(function.get("arguments", "{}"))
                            if not isinstance(note, dict) or set(note) - {"summary", "next_step", "needs_attention"}:
                                raise ValueError("Expected summary, optional next_step and needs_attention")
                            for key in ("summary", "next_step"):
                                if not isinstance(note.get(key, ""), str) or len(note.get(key, "")) > MAX_PROGRESS_NOTE_CHARS:
                                    raise ValueError(f"{key} must be a string of at most 2000 characters")
                            if not note.get("summary", "").strip() or type(note.get("needs_attention", False)) is not bool:
                                raise ValueError("Provide a summary and boolean needs_attention")
                            progress.record_progress(name, note["summary"], note.get("next_step", ""),
                                needs_attention=note.get("needs_attention", False))
                            adaptive.current_step = note.get("next_step", "")
                            adaptive.findings = list(dict.fromkeys(adaptive.findings + [note["summary"]]))[-24:]
                            value = {"accepted": True, "done": False}
                        except (ValueError, TypeError) as exc:
                            value = {"error": "invalid_progress", "message": str(exc)}
                        record_tool(call, value)
                        continue
                    progress.set(name, str(function.get("name", "tool")), iteration + 1, task.iterations)
                    if function.get("name") in {"sandbox_exec", "request_package"}:
                        actions += 1
                    value = self._tool(workspaces.manager, session, call, cancel, ctx=ctx, actor=name,
                        approval_wait=lambda waiting: progress.approval_wait(name,
                            waiting, iteration + 1, task.iterations))
                    if function.get("name") in {"sandbox_exec", "request_package"}:
                        progress.record_progress(name, str(function.get("name")) + " completed: " +
                            json.dumps({k: value[k] for k in ("exit_code", "error", "cancelled") if k in value}), tool=True)
                    record_tool(call, value)
                else:
                    blocked("iteration_limit", "Assigned model-round budget exhausted before structured completion.")
        except Exception as exc:
            if not cancel.is_set():
                log.exception("Worker %s failed", name)
            capacity = "context_capacity_stop" in adaptive.active_flags
            blocked("cancelled" if cancel.is_set() else "context_capacity" if capacity else "worker_error", str(exc)[:MAX_WORKER_ERROR_CHARS],
                    "cancelled" if cancel.is_set() else "partial" if capacity else "failed")
        finally:
            self.chat.close(name)
            # The assignment has drained; its shared client remains available
            # for reuse until the coordinator closes the entire batch.
            result["model_resident"] = True
            # Verification is independent of the model budget and still runs on
            # partial work. Cancellation skips checks instead of starting new tools.
            progress.set(name, "verifying", result["iterations"], task.iterations)
            if result["stop_reason"] == "preflight_failed":
                result["acceptance"] = [{"check": c, "status": "skipped", "reason": "preflight_failed", "exit_code": None}
                                        for c in task.acceptance]
            else:
                result["acceptance"] = last_acceptance if last_acceptance is not None else run_checks(workspaces.manager, session, task.acceptance, cancel, "acceptance")
            if task.acceptance:
                passed = all(r["status"] == "passed" for r in result["acceptance"])
                result["verification_status"] = "passed" if passed else (
                    "failed" if any(r["status"] == "failed" for r in result["acceptance"]) else "skipped")
                if not passed:
                    result["blockers"].append("Acceptance checks did not all pass; inspect acceptance results.")
                    if result["status"] == "completed":
                        result.update(status="partial", stop_reason="acceptance_failed")
            if cancel.is_set():
                result.update(status="cancelled", stop_reason="cancelled")
                if "Request cancelled." not in result["blockers"]:
                    result["blockers"].append("Request cancelled.")
            result["budget"] = {"iterations_allocated": task.iterations,
                "iterations_used": result["iterations"],
                "iterations_remaining": task.iterations - result["iterations"],
                "tool_calls_used": actions, "generation_token_limit": self.config.max_tokens,
                "preflight_checks_run": sum(r["status"] != "skipped" for r in result["preflight"]),
                "acceptance_checks_run": sum(r["status"] != "skipped" for r in result["acceptance"])}
            checkpoint(journal / "acceptance.json", result["acceptance"])
            result["duration_seconds"] = round(time.monotonic() - started, 2)
            resource_monitor.report("worker.assignment_s", result["duration_seconds"],
                identity=resource_monitor.identity(self.config.shared_model.alias, getattr(client, "router", None)),
                outcome="ok" if result["status"] == "completed" else result["status"], group=worker_type)
            try:
                with resource_monitor.measure("worker.snapshot_s", identity=resource_monitor.identity(self.config.shared_model.alias, getattr(client, "router", None)), group=worker_type):
                    workspaces.collect(name, session, result, messages)
            except Exception as exc:
                result["artifact_error"] = str(exc)
                if result["status"] == "completed":
                    result["status"] = "partial"
            if result["status"] != "completed" and not result["next_step"]:
                result["next_step"] = "Inspect blockers and check results, then continue the saved workspace with a focused task and budget."
            adaptive.verification_results = result["acceptance"]
            adaptive.verified = result["verification_status"] == "passed"
            adaptive.finalized = True
            adaptive.completion = {"status": result["status"], "verification": result["verification_status"]}
            adaptive.checkpoint()
            result["adaptive"] = adaptive.snapshot()
            client.adaptive_control = None
            result["done"] = True
            checkpoint(journal / "result.json", result)
            progress.finish(name, result["status"], result["iterations"], task.iterations, done=True)
            checkpoint(journal / "progress.json", progress.snapshot(name))
        return result

    @staticmethod
    def _apply_report(result, report):
        result.update(status=report["status"], reported_status=report["status"],
            result=report["result"], reported_artifacts=report["artifacts"],
            blockers=list(report["blockers"]), next_step=report["next_step"],
            completion_protocol="valid", stop_reason="reported_" + report["status"])
        if result["status"] == "completed" and result["blockers"]:
            result.update(status="partial", stop_reason="reported_blockers")

    @staticmethod
    def _tool(manager, session, call, cancel, *, ctx=None, actor="Coordinator", approval_wait=None):
        if cancel.is_set():
            return {"cancelled": True}
        try:
            function = call.get("function") or {}
            name = function.get("name")
            # Enforce the allowlist even if a model invents an unexposed tool.
            if name not in {"sandbox_exec", "request_package"}:
                return {"error": "tool_not_allowed", "name": name}
            args = json.loads(function.get("arguments", "{}"))
            if not isinstance(args, dict):
                raise ValueError("Tool arguments must be an object")
            args.pop("summary", None)
            if name == "sandbox_exec":
                if set(args) - {"command", "timeout"}:
                    raise ValueError("Only command and timeout are accepted")
                value = manager.exec(session, args.get("command"), args.get("timeout"), cancel,
                                     caller="delegate:worker").to_dict()
            else:
                if ctx is None:
                    return {"error": "missing_approval_context"}
                from sandbox.package_requests import request_package
                # Preserve the child/batch cancellation chain but route decisions
                # through the parent turn's UI stream. Never resolve its sandbox.
                approval_ctx = SimpleNamespace(
                    cancel_event=cancel, stream_queue=ctx.stream_queue,
                    sandbox_context_id=ctx.sandbox_context_id, chat_id=ctx.chat_id,
                    approval_actor=actor, approval_wait=approval_wait,
                    batch_deadline=getattr(cancel, 'batch_deadline', None),
                    package_reserve_seconds=getattr(cancel, 'package_reserve_seconds', 0),
                )
                value = request_package(args, approval_ctx, manager=manager, session=session)
            for field in ("stdout", "stderr"):
                if len(value.get(field, "")) > MAX_CONTINUATION_FIELD_CHARS:
                    value[field] = value[field][:MAX_CONTINUATION_FIELD_CHARS]
                    value[field + "_truncated"] = True
            return value
        except Exception as exc:
            return {"error": "tool_failed", "message": str(exc)[:MAX_WORKER_ERROR_CHARS]}
