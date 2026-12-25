"""Backend-only fork workers for DAG nodes.

No model-facing tool schema is defined here.  The controller is an app-boundary
adapter around the existing swarm: nodes are scheduling units, while physical
workers are reusable slot leases.  Parent context is inherited as bounded
messages, never represented as native engine KV-cache sharing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading

from swarm.agent_protocol import Assignment, validate_checks
from adaptive_routing.dag_execution import DAGExecution
from adaptive_routing.dag_plan import DAGPlan, FORK_CONTEXT_SIZE, MAX_ACTIVE_FORK_WORKERS
from swarm.fork_context import capabilities, inherit_messages, parent_snapshot


@dataclass
class ForkRecord:
    task_id: str
    node_id: str
    worker_id: str
    status: str = "running"
    result: dict = field(default_factory=dict)
    decision: dict = field(default_factory=dict)
    charged_tools: int = 0
    hidden: bool = True
    worker_type: str = "fork"


class ForkWorkerController:
    """Coordinate backend fork lifecycle and DAG accounting for one plan.

    ``dispatch`` may be a callable or an object with ``dispatch_fork(request)``.
    It must return a mapping containing ``task_id`` and ``worker_id``.  The
    adapter owns slot leases, workspaces and cancellation; this class does not
    start inference itself.  A worker can be reused after its node finishes.
    """
    def __init__(self, plan, dispatch, *, capacity=None, max_active=MAX_ACTIVE_FORK_WORKERS,
                 advance_on_partial=False, allow_model_decision=False,
                 retry_on_partial=False):
        if not isinstance(plan, DAGPlan):
            raise TypeError("plan must be a DAGPlan")
        if type(max_active) is not int or not 1 <= max_active <= MAX_ACTIVE_FORK_WORKERS:
            raise ValueError("Invalid fork concurrency limit")
        if not callable(dispatch) and not callable(getattr(dispatch, "dispatch_fork", None)):
            raise TypeError("dispatch must be callable or provide dispatch_fork")
        self.plan = plan
        self.dispatch = dispatch
        self.capacity = capacity
        self.execution = DAGExecution(plan, advance_on_partial=advance_on_partial,
                                      allow_model_decision=allow_model_decision,
                                      retry_on_partial=retry_on_partial)
        self.max_active = max_active
        self.records = {}
        self.by_task = {}
        self.pending_results = {}
        self.pending_charges = {}
        self._lock = threading.RLock()
        self.capabilities = capabilities()

    def _context_capacity(self, worker_id):
        if self.capacity is not None:
            return self.capacity(worker_id)
        getter = getattr(self.dispatch, "context_capacity", None)
        if getter is not None:
            return getter(worker_id)
        # A test/embedding adapter can explicitly declare support.  Production
        # swarm adapters must provide the real WorkerSpec.context_size.
        return FORK_CONTEXT_SIZE

    def _dispatch(self, request):
        method = getattr(self.dispatch, "dispatch_fork", None)
        return method(request) if method is not None else self.dispatch(request)

    def charge_tools(self, node_id, count=1):
        """Charge one action before the worker runtime executes it.

        The node reservation exists before dispatch returns, so a fast worker can
        charge tools even while its task record is still being published.
        """
        with self._lock:
            node = self.plan.node(node_id)
            if node.status != "running" or node_id not in self.execution.active:
                raise ValueError("Fork node is not active")
            remaining = self.plan.charge(node_id, count)
            record = self.records.get(node_id)
            if record is None:
                self.pending_charges[node_id] = self.pending_charges.get(node_id, 0) + count
            else:
                record.charged_tools += count
            return remaining

    @staticmethod
    def _rollback(node, execution, node_id):
        node.status = "pending"
        node.attempts = max(0, node.attempts - 1)
        # A failed dispatch has not produced a worker result.  Remove any
        # speculative charges and pending early-completion state as well.
        used = node.result.get("used_tools", 0)
        if used:
            node.result = {k: v for k, v in node.result.items() if k != "used_tools"}
        execution.active.pop(node_id, None)

    def start(self, node_id, *, worker_id=None, parent_messages=None, memory=None,
              iterations=None, acceptance=(), preflight=(), source_task=None):
        # Reserve the node under the lock, but never hold that lock while waiting
        # for the swarm command thread.  Harvesting a fast result may need the
        # same controller lock.
        with self._lock:
            if len(self.execution.active) >= self.max_active:
                raise ValueError("Fork worker concurrency limit reached")
            node = self.plan.node(node_id)
            if node.status != "pending" or node not in self.plan.ready():
                raise ValueError(f"Node {node_id} is not ready")
            capacity = self._context_capacity(worker_id)
            if type(capacity) is not int or capacity < FORK_CONTEXT_SIZE:
                raise ValueError(
                    f"Fork requires a {FORK_CONTEXT_SIZE}-token slot; configured capacity is "
                    f"{capacity}. Update the worker slot; the context was not silently reduced.")
            snapshot = parent_snapshot(parent_messages or [], memory=memory)
            messages = inherit_messages(snapshot, include_system=False)
            if not messages:
                messages = [{"role": "user", "content": "No parent messages were supplied."}]
            if iterations is None:
                iterations = max(1, min(node.tool_budget, 16))
            if type(iterations) is not int or not 1 <= iterations <= 128:
                raise ValueError("Fork iterations must be between 1 and 128")
            assignment = Assignment(node.task, iterations, validate_checks(list(acceptance)), validate_checks(list(preflight)))
            reservation = worker_id or f"pending:{node_id}"
            self.execution.begin(node_id, reservation)

        request = {
            "node_id": node_id, "assignment": assignment,
            "worker_id": worker_id, "messages": messages,
            "hidden": True, "worker_type": "fork",
            "tool_budget": node.tool_budget, "source_task": source_task,
            "charge_tools": lambda count=1: self.charge_tools(node_id, count),
        }
        try:
            accepted = self._dispatch(request)
            if not isinstance(accepted, dict) or not accepted.get("task_id"):
                raise ValueError("Fork dispatch did not return a task ID")
            task_id = accepted["task_id"]
            if not isinstance(task_id, str) or not task_id:
                raise ValueError("Fork dispatch returned an invalid task ID")
            accepted_worker = accepted.get("worker_id") or worker_id
            if not isinstance(accepted_worker, str) or not accepted_worker:
                raise ValueError("Fork dispatch returned an invalid worker ID")
            accepted_capacity = self._context_capacity(accepted_worker)
            if type(accepted_capacity) is not int or accepted_capacity < FORK_CONTEXT_SIZE:
                raise ValueError("Fork dispatch selected a slot without sufficient context")
            with self._lock:
                if task_id in self.by_task:
                    raise ValueError("Duplicate fork task ID")
                if node_id in self.records:
                    raise ValueError("Fork node already has an accepted task")
                record = ForkRecord(task_id, node_id, accepted_worker)
                record.charged_tools = self.pending_charges.pop(node_id, 0)
                self.records[node_id] = record
                self.by_task[task_id] = record
                self.execution.active[node_id] = record.worker_id
                pending = self.pending_results.pop(task_id, None)
        except Exception:
            with self._lock:
                # The adapter must not report success after starting a worker.
                # If it did, its accepted task ID is retained for explicit
                # recovery instead of silently forgetting a live worker.
                if 'task_id' not in locals():
                    used = node.result.get("used_tools", 0)
                    self.plan.used_tools -= used
                    self.pending_charges.pop(node_id, None)
                    self.pending_results.clear()
                    self._rollback(node, self.execution, node_id)
                raise

        if pending is not None:
            with self._lock:
                self._finish_locked(record, pending)
        return {"accepted": True, "task_id": task_id, "node_id": node_id,
                "worker_id": record.worker_id, "worker_type": "fork", "hidden": True,
                "context": self.capabilities.to_dict(),
                "parent_messages_inherited": len(messages)}

    def _finish_locked(self, record, result):
        if record.status != "running":
            return {"task_id": record.task_id, "status": record.status, "decision": record.decision}
        if not isinstance(result, dict):
            result = {"status": "partial", "result": str(result)}
        budget = result.get("budget") or {}
        if not isinstance(budget, dict):
            raise ValueError("Fork result budget must be an object")
        used = budget.get("tool_calls_used")
        if type(used) is not int or used < 0:
            raise ValueError("Fork result has an invalid tool call count")
        instrumented = bool(result.get("tool_charges_recorded", False))
        if instrumented and used != record.charged_tools:
            raise ValueError("Fork tool charge count does not match runtime accounting")
        if not instrumented and used < record.charged_tools:
            raise ValueError("Fork result reports fewer actions than already charged")

        # Validate all accounting before changing either the record or the DAG.
        # A malformed result must remain retryable through the normal harvest
        # path instead of stranding a running node with a finished record.
        delta = 0 if instrumented else used - record.charged_tools
        node = self.plan.node(record.node_id)
        if node.result.get("used_tools", 0) + delta > node.tool_budget:
            raise ValueError("DAG tool budget exhausted")
        if self.plan.used_tools + delta > self.plan.global_tool_budget:
            raise ValueError("DAG tool budget exhausted")

        record.status = result.get("status", "partial")
        record.result = dict(result)
        if delta:
            self.plan.charge(record.node_id, delta)
        record.charged_tools = used
        try:
            decision = self.execution.finish(record.node_id, record.result)
        except Exception as exc:
            decision = {"decision": "blocked", "error": str(exc)[:2000]}
            record.status = "blocked"
        record.decision = decision
        record.result["dag_used_tools"] = node.result.get("used_tools", 0)
        self.execution.active.pop(record.node_id, None)
        return {"task_id": record.task_id, "node_id": record.node_id, "status": record.status,
                "decision": decision, "dag": self.plan.to_dict()}

    def finish(self, task_id, result):
        with self._lock:
            record = self.by_task.get(task_id)
            if record is None:
                # A worker can complete before dispatch publishes its record.
                self.pending_results[task_id] = result
                return {"task_id": task_id, "status": "pending",
                        "decision": {"decision": "pending"}}
            return self._finish_locked(record, result)

    def retry(self, node_id, *, refactor=False):
        with self._lock:
            node = self.plan.node(node_id)
            if node.status not in {"partial", "failed", "blocked"}:
                raise ValueError("Only an unfinished node can be retried")
            previous = self.records.get(node_id)
            if previous is not None and previous.status == "running":
                raise ValueError("Cannot retry a node with a running fork")
            updated = self.plan.retry(node_id, refactor=refactor)
            self.execution.active.pop(node_id, None)
            # A retry is a new worker lease.  Retire the old task record so it
            # cannot block the next dispatch or receive a duplicate result.
            if previous is not None:
                self.by_task.pop(previous.task_id, None)
                self.records.pop(node_id, None)
            self.pending_charges.pop(node_id, None)
            return updated.to_dict()

    def decompose(self, node_id, children):
        with self._lock:
            result = self.execution.decompose(node_id, children)
            self.records.pop(node_id, None)
            return result

    def snapshot(self):
        with self._lock:
            return {"worker_type": "fork", "hidden": True, "max_active": self.max_active,
                    "active": dict(self.execution.active),
                    "records": {key: {"task_id": value.task_id, "node_id": value.node_id,
                                      "worker_id": value.worker_id, "status": value.status,
                                      "decision": value.decision}
                                for key, value in self.records.items()},
                    "dag": self.plan.to_dict(), "context": self.capabilities.to_dict()}
