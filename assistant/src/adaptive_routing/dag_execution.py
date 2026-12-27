"""Adapter between DAG nodes and the existing worker runtime.

No model tool is defined here.  A backend caller supplies a DAG, a node and a
worker result; this module performs deterministic accounting and policy.
"""
from __future__ import annotations

from dataclasses import dataclass

from adaptive_routing.dag_plan import DAGPlan, MAX_ACTIVE_FORK_WORKERS, MAX_NODES_PER_STAGE

ADAPTER_MAX_RETRIES = 2
ADAPTER_MIN_REMAINING_TO_RETRY = 2


@dataclass
class NodeExecution:
    node_id: str
    worker_id: str
    result: dict
    decision: str


class DAGExecution:
    """Backend policy for advancing, retrying, or decomposing DAG nodes.

    The executor is deliberately separate from inference.  It can be used by a
    future backend controller without adding a tool to the main model catalog.
    """
    def __init__(self, plan: DAGPlan, *, advance_on_partial=False, allow_model_decision=False,
                 retry_on_partial=True):
        if not isinstance(plan, DAGPlan):
            raise TypeError("plan must be a DAGPlan")
        self.plan = plan
        self.advance_on_partial = bool(advance_on_partial)
        self.allow_model_decision = bool(allow_model_decision)
        self.retry_on_partial = bool(retry_on_partial)
        self.active = {}

    def begin(self, node_id, worker_id, allow_partial=False):
        if len(self.active) >= MAX_ACTIVE_FORK_WORKERS:
            raise ValueError("Fork worker concurrency limit reached")
        if worker_id in self.active.values():
            raise ValueError("Worker is already assigned to a node")
        node = self.plan.start(node_id, allow_partial=allow_partial or self.advance_on_partial)
        self.active[node_id] = worker_id
        return node

    def charge_tools(self, node_id, count):
        return self.plan.charge(node_id, count)

    def finish(self, node_id, result, *, decision=None):
        """Apply a worker result and return the backend's next decision.

        Partial results never advance successors by default.  The backend may
        explicitly enable partial advancement, or a model-provided decision may
        be accepted only when that policy is enabled.
        """
        node = self.plan.node(node_id)
        if node_id not in self.active:
            raise ValueError("Node is not active")
        if decision is not None and not self.allow_model_decision:
            raise ValueError("Model retry/decomposition decisions are disabled by backend policy")
        status = result.get("status", "partial") if isinstance(result, dict) else "partial"
        if status not in {"completed", "partial", "failed", "blocked"}:
            status = "partial"
        self.plan.finish(node_id, status, result)
        self.active.pop(node_id, None)
        if decision is None:
            decision = self._default_decision(node, status)
        if decision == "advance":
            if status != "completed" and not self.advance_on_partial:
                raise ValueError("Partial nodes cannot advance by default")
            return {"decision": "advance", "node": node.to_dict(), "ready": [n.id for n in self.plan.ready()]}
        if decision == "retry":
            node = self.plan.retry(node_id)
            return {"decision": "retry", "node": node.to_dict(), "ready": [n.id for n in self.plan.ready()]}
        if decision == "refactor":
            node = self.plan.retry(node_id, refactor=True)
            return {"decision": "refactor", "node": node.to_dict(), "ready": [n.id for n in self.plan.ready()]}
        if decision == "decompose":
            raise ValueError("Decomposition requires explicit child node specifications")
        if decision == "hold":
            return {"decision": "hold", "node": node.to_dict(),
                    "ready": [n.id for n in self.plan.ready()]}
        raise ValueError("Unknown node decision")

    def _default_decision(self, node, status):
        if status == "completed":
            return "advance"
        if self.retry_on_partial and node.retries < ADAPTER_MAX_RETRIES and self.plan.remaining() >= ADAPTER_MIN_REMAINING_TO_RETRY:
            return "retry"
        return "hold"

    def decompose(self, node_id, children):
        if node_id not in self.active and self.plan.node(node_id).status not in {"partial", "failed", "blocked", "running"}:
            raise ValueError("Node cannot be decomposed in its current state")
        result = self.plan.decompose(node_id, children)
        self.active.pop(node_id, None)
        return {"decision": "decompose", "children": [n.to_dict() for n in result],
                "ready": [n.id for n in self.plan.ready()]}

    def snapshot(self):
        return {"active": dict(self.active), "dag": self.plan.to_dict()}
