"""Request-scoped workers coordinated by the original assistant conversation.

One scheduler thread serializes board/workspace mutations. It performs no model
inference itself; the assistant owns slot 0 and retains its full conversation.
"""
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import replace
import json
import queue
import threading
import time

from agent_config import AgentConfig, WorkerSpec
from agent_orchestrator import WorkerPool, worker_control_tools
from agent_workspace import checkpoint

CONTROL_NAMES = {"worker_messages", "delegate_worker", "delegate_workers", "workers_status", "inspect_worker", "review_worker",
                 "interrupt_worker", "collect_worker", "swarm_exec", "finish_swarm", "refresh_candidate"}


def live_tools():
    try:
        config = AgentConfig.load()
    except (OSError, ValueError, TypeError):
        # Invalid worker settings must not prevent ordinary assistant startup.
        # Starting a session still validates the actual operator configuration.
        config = AgentConfig(workers=tuple(WorkerSpec(slot) for slot in range(1, 9)))
    schemas = worker_control_tools(config)
    for schema in schemas:
        if schema["function"]["name"] == "inspect_worker":
            schema["function"]["parameters"]["properties"]["journal"] = {
                "type": "string", "enum": ["assignment", "progress", "transcript", "preflight",
                                            "acceptance", "result", "continuation"],
                "description": "Read the latest 12000 bytes of a backend worker journal instead of a workspace file."}
    from sandbox_tools import SANDBOX_EXEC_SCHEMA
    tool = deepcopy(SANDBOX_EXEC_SCHEMA)
    tool["function"]["name"] = "swarm_exec"
    tool["function"]["description"] = (
        "Work directly alongside your helpers on their integrated candidate: inspect files, repair "
        "conflicts or run combined checks. Ordinary sandbox_exec operates on your own "
        "parent workspace. Inspect/collect worker results here; originals are never auto-overwritten.")
    schemas.append(tool)
    schemas.append({"type": "function", "function": {"name": "refresh_candidate",
        "description": "Make scripts you have just written or changed available for NEW helper assignments "
            "by merging your parent workspace edits into the worker candidate with conflict "
            "detection before dispatching tasks that need newly edited scripts. Does not change running worker snapshots.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}})
    schemas.append({"type": "function", "function": {"name": "finish_swarm",
        "description": "Close the current helper session after reviewing its results, whether you used one "
            "background assistant or a full pool. You remain the main assistant and can keep working, "
            "start another helper session or give the final answer. Drain and publish the candidate. "
            "With cancel_running=true, preserve partial "
            "work and stop unfinished tasks. Otherwise all workers must finish and be reviewed first. "
            "Returns candidate_workspace and saved journals for inspection/adoption with sandbox_exec.",
        "parameters": {"type": "object", "properties": {
            "cancel_running": {"type": "boolean", "default": False}}, "additionalProperties": False}}})
    return schemas


class LiveSwarm(WorkerPool):
    def __init__(self, controller, ctx):
        config = AgentConfig.load()
        alias = ctx.model or controller.assistant_model
        config = replace(config, shared_model=replace(config.shared_model, alias=alias))
        super().__init__(config, controller.resources)
        self.commands = queue.Queue()
        self.ready = threading.Event()
        self.ended = threading.Event()
        self.result = None
        self.ctx = ctx
        self.thread = threading.Thread(target=self._serve, name="live-swarm", daemon=True)

    def start(self):
        self.resources.select_model(self.config.shared_model.alias)
        self.thread.start()
        self.ready.wait()
        if self.ended.is_set():
            raise RuntimeError("Worker session failed to start: " + json.dumps(self.result))
        return self

    def _serve(self):
        try:
            self.result = self.run(self.ctx)
        except BaseException as exc:
            self.result = {"status": "failed", "message": str(exc), "done": False}
        finally:
            self.ended.set()
            self.ready.set()
            # Complete any command that lost a race with timeout/cancellation.
            while True:
                try:
                    _, _, future = self.commands.get_nowait()
                except queue.Empty:
                    break
                if not future.done():
                    future.set_result({"session_ended": True, "result": self.result})

    def _serve_commands(self):
        # The pool owns worker lifecycle, snapshots, watchdog and model lease.
        # All inference on slot 0 belongs to the original assistant conversation.
        self.parent_base = dict(self.workspaces.before)
        self.ready.set()
        while not self.cancel.is_set():
            try:
                name, args, future = self.commands.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                self._harvest()
                if name == "snapshot":
                    self._scan_health()
                    value = self.snapshot()
                elif name == "journal":
                    self.assistant_messages = args["messages"]
                    checkpoint(self.journal / "transcript.json", self.assistant_messages)
                    value = {"saved": True}
                elif name == "finish_swarm":
                    if set(args) - {"cancel_running"} or type(args.get("cancel_running", False)) is not bool:
                        raise ValueError("Expected optional boolean cancel_running")
                    if not args.get("cancel_running") and (self._running() or self._board()["needs_review"]):
                        value = {"accepted": False, "error": "Wait for and review every task, or set cancel_running=true"}
                    else:
                        self.session_report.update(
                            status="partial" if args.get("cancel_running") else "completed",
                            result="Worker session managed by the main assistant.")
                        future.set_result({"accepted": True})
                        return
                elif name == "inspect_worker" and "journal" in args:
                    if set(args) - {"task_id", "journal"}:
                        raise ValueError("Use journal or path, not both")
                    journal_name = args["journal"]
                    if journal_name not in {"assignment", "progress", "transcript", "preflight",
                                            "acceptance", "result", "continuation"}:
                        raise ValueError("Unknown worker journal")
                    value = self._inspect({"task_id": args.get("task_id")})
                    path = self.workspaces.root / args["task_id"] / (journal_name + ".json")
                    try:
                        with path.open("rb") as stream:
                            size = stream.seek(0, 2)
                            stream.seek(max(0, size - 12000))
                            data = stream.read(12000)
                        value["journal"] = {"name": journal_name, "content": data.decode("utf-8", "replace"),
                                            "truncated": size > 12000, "portion": "tail"}
                    except FileNotFoundError:
                        value["journal"] = {"name": journal_name, "not_yet_available": True}
                elif name == "refresh_candidate":
                    from agent_workspace import copy_snapshot, manifest, merge_snapshot
                    if args:
                        raise ValueError("refresh_candidate takes no arguments")
                    import tempfile
                    with tempfile.TemporaryDirectory(dir=self.workspaces.root) as folder:
                        from pathlib import Path
                        source = Path(folder)
                        with self.workspaces.manager._session_lock(self.workspaces.parent):
                            copy_snapshot(self.workspaces.parent.workspace, source,
                                          self.workspaces.manager.config, self.cancel)
                        value = merge_snapshot(self.workspaces.manager, self.integration,
                                               self.parent_base, source, self.cancel)
                        if value["integrated"]:
                            self.parent_base = manifest(source)
                elif name == "swarm_exec":
                    call = {"id": "main-candidate", "function": {"name": "sandbox_exec",
                            "arguments": json.dumps(args)}}
                    value = self._tool(self.workspaces.manager, self.integration, call,
                                       self.cancel, ctx=self.ctx, actor="Assistant")
                else:
                    pending = self._pending_supervision()
                    if pending and name in {"delegate_worker", "delegate_workers", "workers_status"}:
                        raise ValueError("Inspect/review or interrupt flagged tasks before scheduling/waiting: " +
                                         ", ".join(pending))
                    handlers = {"worker_messages": self.chat.read,
                        "delegate_worker": self._dispatch, "delegate_workers": self._dispatch_many,
                        "inspect_worker": self._inspect,
                        "review_worker": self._review_worker, "interrupt_worker": self._interrupt,
                        "collect_worker": self._collect, "workers_status": self._status}
                    if name in {"delegate_worker", "delegate_workers"}:
                        self.progress.set("orchestrator", "dispatching worker", len(self.tasks),
                                          self.config.orchestrator.max_tasks)
                    value = handlers[name](args)
                self._checkpoint_board()
                future.set_result(value)
            except Exception as exc:
                future.set_result({"error": "swarm_control_failed", "message": str(exc)[:4000]})
            finally:
                if self.progress.snapshot("orchestrator").get("phase") != "orchestrating":
                    self.progress.set("orchestrator", "orchestrating", len(self.tasks),
                                      self.config.orchestrator.max_tasks)

    def snapshot(self):
        board = self._board(detailed=False)
        # Bounded summaries go into every inference; inspect_worker returns the
        # exact assignment, checks, and evidence without relying on old turns.
        for task_id, item in self.tasks.items():
            task = board["tasks"][task_id]
            task["task"] = item["assignment"].task[:1600]
            task["iterations_allocated"] = item["assignment"].iterations
            task["acceptance_checks"] = len(item["assignment"].acceptance)
            task["preflight_checks"] = len(item["assignment"].preflight)
            task["resume_from"] = {"batch_id": self.progress.batch_id, "agent_id": task_id}
            task["snapshot_complete"] = bool((item.get("result") or {}).get("snapshot_complete"))
        board["note"] = "Live telemetry is evidence, not worker chain of thought. inspect_worker reads journals/files."
        return board

    def command(self, name, args):
        future = Future()
        self.commands.put((name, args, future))
        while not future.done():
            if self.ended.wait(0.02) and not future.done():
                return {"session_ended": True, "result": self.result}
        value = future.result()
        if name == "finish_swarm" and value.get("accepted"):
            self.thread.join()
            return self.result
        return value

    def _wait_events(self, seconds):
        # Let /append wake waits without cancelling unaffected workers.
        deadline = None if seconds is None else time.monotonic() + seconds
        while not self.ctx.update_event.is_set():
            quantum = min(0.1, max(0, deadline - time.monotonic())) if deadline is not None else 0.1
            events, expired = super()._wait_events(quantum)
            if events or not expired or self._budget()["wrap_up_now"] or (deadline is not None and time.monotonic() >= deadline):
                return events, expired
        return [{"kind": "user_update_pending"}], False

    def quiesce(self):
        # Called before a router restart, including while main inference holds
        # the resource lock. Do not join the lease-owning thread here.
        if not self.ready.is_set() or self.ended.is_set():
            return
        self.cancel.set()
        with self._clients_lock:
            clients = list(self._clients)
        for client in clients:
            client.close()

    def close(self):
        self.quiesce()
        if self.thread.ident is not None:
            self.thread.join()
        return self.result


async def close_swarm(ctx):
    import asyncio
    swarm = getattr(ctx, "swarm", None)
    if swarm is None:
        return None
    result = await asyncio.to_thread(swarm.close)
    ctx.swarm = None
    ctx.last_swarm_result = result
    return result
