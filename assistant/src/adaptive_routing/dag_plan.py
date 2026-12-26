"""Backend-owned DAG planning, budgets, recovery, and persistence.

The model describes stages and nodes.  It never chooses tool budgets or
recovery actions.  This module is independent of inference and worker code so
the main controller and fork adapters share exactly the same accounting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import re

from adaptive_routing.task_plan import (
    BUDGETS, GLOBAL_TOOL_BUDGET, PHASE_CAPS, cap_stage_budgets,
)

# Module policy and limits (preserve defaults unless intentionally tuning).
MAX_NODE_TASK_CHARS = 16000
MAX_NODE_LIST_ITEMS = 32
MAX_REQUIREMENT_CHARS = 2000
MIN_DAG_STAGES = 2
MAX_DAG_STAGES = 4

STAGES = ("exploration", "implementation", "execution_testing", "delivery")
DECOMPOSITION_STAGE = "decomposition"
ALL_STAGES = STAGES + (DECOMPOSITION_STAGE,)
STAGE_ALIASES = {
    "exploration": "exploration", "explore": "exploration",
    "implementation": "implementation", "implement": "implementation",
    "execution_testing": "execution_testing", "execution/testing": "execution_testing",
    "execution-testing": "execution_testing", "testing": "execution_testing", "verify": "execution_testing",
    "delivery": "delivery", "final_delivery": "delivery", "finalize": "delivery", "final": "delivery",
}
PHASE_FOR_STAGE = {"exploration": "explore", "implementation": "implement",
                   "execution_testing": "verify", "delivery": "finalize"}
PRIORITY_FOR_STAGE = {"exploration": 1, "implementation": 0,
                      "execution_testing": 2, "delivery": 3}
ROUTING_POINTS = 20
MAX_NODES_PER_STAGE = 3
MAX_NODE_TOOL_BUDGET = 20
MAX_RETRIES = 2
MAX_DECOMPOSITIONS = 1
DECOMPOSITION_TOOL_BUDGET = 20
DAG_NORMAL_TOOL_BUDGET = 100
DAG_RETRY_TOOL_BUDGET = 25
DAG_GLOBAL_TOOL_BUDGET = DAG_NORMAL_TOOL_BUDGET + DECOMPOSITION_TOOL_BUDGET + DAG_RETRY_TOOL_BUDGET
DECOMPOSITION_MAX_NODES = 3
# Compatibility names used by older fork adapters.  New retries use the
# checkpoint allowance rather than adding a fixed amount of budget.
RETRY_TOOL_BUDGET = 2
REFACTOR_TOOL_BUDGET = 2
FLAGS = frozenset({"backend_implementation", "frontend_implementation",
                   "network_ipc_implementation", "investigation", "testing",
                   "refactor", "documentation", "delivery"})
IMPLEMENTATION_FLAGS = frozenset({"backend_implementation", "frontend_implementation",
                                  "network_ipc_implementation"})
COMPLEXITY = frozenset({"low", "medium", "high"})
IMPORTANCE = frozenset({"low", "medium", "high"})
ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}")
# Importance has a slightly larger distribution than complexity.
COMPLEXITY_WEIGHT = {"low": 1, "medium": 2, "high": 3}
IMPORTANCE_WEIGHT = {"low": 1, "medium": 4, "high": 7}


DAG_STAGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "enum": list(STAGES)},
        "title": {"type": "string"},
        "phase": {"type": "string", "enum": list(PHASE_CAPS)},
        "priority": {"type": "integer", "enum": list(BUDGETS)},
    }, "required": ["id", "title", "phase", "priority"],
}

DAG_SCHEMA = {
    "type": "object",
    "description": "Declare stages first, then nodes. The backend assigns all tool budgets and controls decomposition.",
    "properties": {
        "stages": {"type": "array", "minItems": MIN_DAG_STAGES, "maxItems": MAX_DAG_STAGES, "items": DAG_STAGE_SCHEMA},
        "nodes": {"type": "array", "minItems": 1, "maxItems": MAX_NODES_PER_STAGE * len(STAGES), "items": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "id": {"type": "string", "pattern": "^" + ID_RE.pattern + "$"},
                "stage": {"type": "string", "enum": list(STAGES)},
                "task": {"type": "string", "minLength": 1, "maxLength": MAX_NODE_TASK_CHARS, "pattern": "\\S"},
                "predecessors": {"type": "array", "items": {"type": "string", "pattern": "^" + ID_RE.pattern + "$"}, "uniqueItems": True},
                "flags": {"type": "array", "minItems": 1, "maxItems": 16,
                          "items": {"type": "string", "enum": sorted(FLAGS)}, "uniqueItems": True},
                "complexity": {"type": "string", "enum": sorted(COMPLEXITY)},
                "importance": {"type": "string", "enum": sorted(IMPORTANCE)},
                "requirements": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["id", "stage", "task", "flags", "predecessors"],
        }},
    },
    "required": ["stages", "nodes"], "additionalProperties": False,
}


def canonical_stage(value, *, decomposition=False):
    if decomposition and isinstance(value, str) and value.strip().lower() == DECOMPOSITION_STAGE:
        return DECOMPOSITION_STAGE
    if not isinstance(value, str) or value.strip().lower() not in STAGE_ALIASES:
        raise ValueError("stage must be exploration, implementation, execution_testing, or delivery")
    return STAGE_ALIASES[value.strip().lower()]


def _text(value, label, maximum=MAX_NODE_TASK_CHARS):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{label} must be a nonempty string of at most {maximum} characters")
    return value.strip()


def _strings(value, label, maximum=MAX_NODE_LIST_ITEMS):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f"{label} must be a list of at most {maximum} strings")
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item) > MAX_REQUIREMENT_CHARS:
            raise ValueError(f"{label} contains an invalid string")
        result.append(item.strip())
    return list(dict.fromkeys(result))


def _ident(value, label="node id"):
    value = _text(value, label, 64)
    if not ID_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def node_score(complexity="medium", importance="medium"):
    """Deterministic backend score; importance has the larger weight."""
    if complexity not in COMPLEXITY_WEIGHT or importance not in IMPORTANCE_WEIGHT:
        raise ValueError("Invalid node complexity or importance")
    return COMPLEXITY_WEIGHT[complexity] + IMPORTANCE_WEIGHT[importance]


def node_budget(flags, complexity="medium", importance="medium", *, stage_budget=None):
    """Map complexity + importance to a bounded node tool allowance."""
    flags = frozenset(flags)
    if flags - FLAGS:
        raise ValueError("Unknown node flags: " + ", ".join(sorted(flags - FLAGS)))
    value = 2 + node_score(complexity, importance)
    if stage_budget is not None:
        if type(stage_budget) is not int or stage_budget < 1:
            raise ValueError("Stage tool budget must be a positive integer")
        value = min(value, stage_budget)
    if "refactor" in flags:
        value = min(value, 2)
    return max(1, min(MAX_NODE_TOOL_BUDGET, value))


def partial_result_policy(importance, *, decompositions=0):
    """Low may advance; medium/high require recovery, not a forced strategy."""
    if importance not in IMPORTANCE_WEIGHT:
        raise ValueError("Invalid node importance")
    if importance == "low":
        return "advance"
    return "recover"


def default_stage_budgets():
    return {stage: min(BUDGETS[priority], PHASE_CAPS[PHASE_FOR_STAGE[stage]])
            for stage, priority in PRIORITY_FOR_STAGE.items()}


def normalize_stage_budgets(budgets, maximum=GLOBAL_TOOL_BUDGET, *, stages=None):
    """Normalize declared stage envelopes within the shared global ceiling."""
    if not isinstance(budgets, dict):
        raise ValueError("Stage budgets must be an object")
    defaults = default_stage_budgets()
    stages = tuple(stages or STAGES)
    result = {}
    for stage in stages:
        value = budgets.get(stage, defaults.get(stage, DECOMPOSITION_TOOL_BUDGET))
        if type(value) is not int or value < 1:
            raise ValueError(f"Invalid budget for stage {stage}")
        cap = DECOMPOSITION_TOOL_BUDGET if stage == DECOMPOSITION_STAGE else defaults.get(stage, MAX_NODE_TOOL_BUDGET)
        result[stage] = min(value, cap)
    if sum(result.values()) > maximum:
        if maximum < len(stages):
            # Legacy direct-planner tests use tiny envelopes.  Keep one call per
            # declared stage; the global charge check remains the hard ceiling.
            return {stage: 1 for stage in stages}
        temporary = [{"budget": result[stage]} for stage in stages]
        cap_stage_budgets(temporary, maximum)
        result = {stage: item["budget"] for stage, item in zip(stages, temporary)}
    return result


@dataclass
class DAGNode:
    id: str
    stage: str
    task: str
    predecessors: list[str] = field(default_factory=list)
    successors: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    complexity: str = "medium"
    importance: str = "medium"
    dependencies: list[str] = field(default_factory=list)
    requirements: list[str] = field(default_factory=list)
    tool_budget: int = 0
    status: str = "pending"
    attempts: int = 0
    retries: int = 0
    decompositions: int = 0
    parent_id: str | None = None
    result: dict = field(default_factory=dict)
    stage_budget: int = 0
    checkpoint: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("Each DAG node must be an object")
        input_fields = {"id", "node_name", "name", "stage", "task", "description", "predecessors",
                        "successors", "flags", "complexity", "importance", "dependencies", "requirements",
                        "tool_budget", "parent_id"}
        runtime_fields = {"status", "attempts", "retries", "decompositions", "result",
                          "stage_budget", "checkpoint"}
        derived_fields = {"remaining_budget", "score"}
        unknown = set(raw) - input_fields - runtime_fields - derived_fields
        if unknown:
            raise ValueError("Unknown DAG node fields: " + ", ".join(sorted(unknown)))
        ident = _ident(raw.get("id", raw.get("node_name", raw.get("name"))))
        restoring = "status" in raw
        stage = canonical_stage(raw.get("stage"), decomposition=restoring or raw.get("parent_id") is not None)
        task = _text(raw.get("task", raw.get("description")), f"{ident}.task")
        flags = _strings(raw.get("flags"), f"{ident}.flags", 16)
        if not flags:
            raise ValueError(f"{ident}.flags must contain at least one backend flag")
        if set(flags) - FLAGS:
            raise ValueError(f"{ident} has unknown flags: {', '.join(sorted(set(flags) - FLAGS))}")
        if stage == "implementation" and not set(flags) & IMPLEMENTATION_FLAGS:
            raise ValueError(f"{ident} needs a backend/frontend/network implementation flag")
        complexity, importance = raw.get("complexity", "medium"), raw.get("importance", "medium")
        if complexity not in COMPLEXITY or importance not in IMPORTANCE:
            raise ValueError(f"{ident} has invalid complexity or importance")
        predecessors = [_ident(x, f"{ident}.predecessor") for x in _strings(raw.get("predecessors"), f"{ident}.predecessors")]
        successors = [_ident(x, f"{ident}.successor") for x in _strings(raw.get("successors"), f"{ident}.successors")]
        dependencies = [_ident(x, f"{ident}.dependency") for x in _strings(raw.get("dependencies"), f"{ident}.dependencies")]
        requirements = _strings(raw.get("requirements"), f"{ident}.requirements")
        stage_budget = raw.get("stage_budget", DECOMPOSITION_TOOL_BUDGET if stage == DECOMPOSITION_STAGE else MAX_NODE_TOOL_BUDGET)
        if type(stage_budget) is not int or stage_budget < 1:
            raise ValueError(f"{ident}.stage_budget is invalid")
        desired = node_budget(flags, complexity, importance, stage_budget=stage_budget)
        requested = raw.get("tool_budget", desired)
        if type(requested) is not int or not 1 <= requested <= MAX_NODE_TOOL_BUDGET + MAX_RETRIES * RETRY_TOOL_BUDGET:
            raise ValueError(f"{ident}.tool_budget is invalid")
        # New model plans cannot request a budget. Restored plans retain the
        # backend allocation, including a reduced retry allowance.
        budget = requested if restoring else desired
        parent = raw.get("parent_id")
        parent = None if parent is None else _ident(parent, f"{ident}.parent_id")
        node = cls(ident, stage, task, predecessors, successors, flags, complexity, importance,
                   dependencies, requirements, budget, parent_id=parent, stage_budget=stage_budget)
        if restoring:
            node.status = raw["status"]
            if node.status not in {"pending", "running", "completed", "partial", "failed", "blocked", "decomposed"}:
                raise ValueError(f"Invalid persisted status for {ident}")
        for key in ("attempts", "retries", "decompositions"):
            value = raw.get(key, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid persisted {key} for {ident}")
            setattr(node, key, value)
        if "result" in raw:
            if not isinstance(raw["result"], dict):
                raise ValueError(f"Invalid persisted result for {ident}")
            node.result = dict(raw["result"])
        if "checkpoint" in raw:
            if not isinstance(raw["checkpoint"], dict):
                raise ValueError(f"Invalid persisted checkpoint for {ident}")
            node.checkpoint = dict(raw["checkpoint"])
        if restoring:
            node.result.setdefault("attempt_used", node.result.get("used_tools", 0))
        return node

    def to_dict(self):
        return {"id": self.id, "node_name": self.id, "stage": self.stage, "task": self.task,
                "description": self.task, "predecessors": list(self.predecessors),
                "successors": list(self.successors), "flags": list(self.flags),
                "complexity": self.complexity, "importance": self.importance,
                "dependencies": list(self.dependencies), "requirements": list(self.requirements),
                "tool_budget": self.tool_budget, "stage_budget": self.stage_budget,
                "score": node_score(self.complexity, self.importance),
                "remaining_budget": max(0, self.tool_budget - self.result.get("attempt_used", self.result.get("used_tools", 0))),
                "checkpoint": dict(self.checkpoint), "status": self.status,
                "attempts": self.attempts, "retries": self.retries,
                "decompositions": self.decompositions, "parent_id": self.parent_id,
                "result": dict(self.result)}


@dataclass
class DAGPlan:
    nodes: list[DAGNode]
    # Preserve the original positional field order for existing adapters.
    global_tool_budget: int = DAG_GLOBAL_TOOL_BUDGET
    used_tools: int = 0
    revision: int = 0
    routing_points: int = ROUTING_POINTS
    restore: bool = False
    stage_budgets: dict = field(default_factory=dict)
    decomposition_used: bool = False
    stage_order: list[str] = field(default_factory=list)
    stage_specs: list[dict] = field(default_factory=list)
    stage_used: dict = field(default_factory=dict)
    retry_budget: int | None = None

    def __post_init__(self):
        self.set_stage_specs(self.stage_specs)
        if type(self.global_tool_budget) is not int or not 1 <= self.global_tool_budget <= DAG_GLOBAL_TOOL_BUDGET:
            raise ValueError(f"global_tool_budget must be between 1 and {DAG_GLOBAL_TOOL_BUDGET}")
        if self.routing_points != ROUTING_POINTS:
            raise ValueError("The existing 20-point routing budget is immutable")
        self.nodes = list(self.nodes)
        if not self.nodes:
            raise ValueError("DAG requires at least one node")
        self._normalize_edges()
        declared = {n.stage for n in self.nodes}
        if not self.stage_order:
            self.stage_order = [s for s in STAGES if s in declared or s in self.stage_budgets] or list(STAGES)
            if self.decomposition_used and DECOMPOSITION_STAGE not in self.stage_order:
                self.stage_order.append(DECOMPOSITION_STAGE)
        if not self.stage_budgets:
            self.stage_budgets = default_stage_budgets()
        # Keep ordinary, decomposition and retry envelopes disjoint.
        normal_stages = [s for s in self.stage_order if s != DECOMPOSITION_STAGE]
        normal_budgets = {s: self.stage_budgets.get(s, default_stage_budgets().get(s, 1)) for s in normal_stages}
        reserve = (DECOMPOSITION_TOOL_BUDGET
                   if self.global_tool_budget >= DECOMPOSITION_TOOL_BUDGET + len(normal_stages) else 0)
        max_retry = min(DAG_RETRY_TOOL_BUDGET, max(0, self.global_tool_budget - DAG_NORMAL_TOOL_BUDGET - reserve))
        if self.retry_budget is None:
            self.retry_budget = max_retry
        if type(self.retry_budget) is not int or not 0 <= self.retry_budget <= max_retry:
            raise ValueError("Invalid persisted DAG retry budget")
        normal_max = self.global_tool_budget - reserve - self.retry_budget
        self.stage_budgets = normalize_stage_budgets(normal_budgets, normal_max, stages=normal_stages)
        if self.decomposition_used:
            self.stage_budgets[DECOMPOSITION_STAGE] = DECOMPOSITION_TOOL_BUDGET
        self.validate()
        if not self.restore:
            self._allocate_budgets()
        else:
            for node in self.nodes:
                if type(node.tool_budget) is not int or not 1 <= node.tool_budget <= MAX_NODE_TOOL_BUDGET + MAX_RETRIES * RETRY_TOOL_BUDGET:
                    raise ValueError(f"Invalid persisted budget for {node.id}")
        if type(self.used_tools) is not int or not 0 <= self.used_tools <= self.global_tool_budget:
            raise ValueError("Invalid persisted DAG tool usage")
        if sum(n.result.get("used_tools", 0) for n in self.nodes) != self.used_tools:
            raise ValueError("Persisted node and global tool usage do not match")
        # Node receipts determine the ordinary/decomposition usage of each
        # stage. Verify the persisted ledger by stage, not merely in aggregate.
        expected = {stage: 0 for stage in self._stages()}
        for node in self.nodes:
            total = node.result.get("used_tools", 0)
            retry = node.result.get("retry_used", 0)
            if type(total) is not int or total < 0 or type(retry) is not int or not 0 <= retry <= total:
                raise ValueError("Invalid persisted node tool usage")
            expected[node.stage] += total - retry
        if self.stage_used:
            if any(type(value) is not int or value < 0 for value in self.stage_used.values()):
                raise ValueError("Invalid persisted stage tool usage")
            if any(value != expected.get(stage, 0) for stage, value in self.stage_used.items()) or any(
                    value != self.stage_used.get(stage, 0) for stage, value in expected.items()):
                raise ValueError("Persisted DAG stage usage does not match node receipts")
        self.stage_used = expected
        if self.retry_used > self.retry_budget or sum(self.stage_used.values()) + self.retry_used != self.used_tools:
            raise ValueError("Persisted DAG budget pools do not match total usage")

    def set_stage_specs(self, specs):
        """Detached planning metadata, never a second runtime counter source."""
        fields = ("id", "title", "phase", "priority", "budget", "parent_stage")
        self.stage_specs = [{key: spec[key] for key in fields if key in spec}
                            for spec in specs]

    def stage_usage(self, stage):
        """Authoritative initial-attempt and retry charges for this stage."""
        return (self.stage_used.get(stage, 0),
                sum(n.result.get("retry_used", 0) for n in self.nodes if n.stage == stage))

    def _normalize_edges(self):
        by_id = {node.id: node for node in self.nodes}
        for node in self.nodes:
            for predecessor in list(node.predecessors):
                if predecessor in by_id and node.id not in by_id[predecessor].successors:
                    by_id[predecessor].successors.append(node.id)
            for successor in list(node.successors):
                if successor in by_id and node.id not in by_id[successor].predecessors:
                    by_id[successor].predecessors.append(node.id)

    def _stages(self):
        return tuple(self.stage_order) if self.stage_order else STAGES

    def _logical_stage(self, node):
        # Decomposition is a recovery substage of its parent, not a later
        # ordinary stage. A child can therefore depend on completed siblings
        # and can be a prerequisite of a remaining sibling in that stage.
        return self.node(node.parent_id).stage if node.stage == DECOMPOSITION_STAGE and node.parent_id else node.stage

    def validate(self):
        stages = self._stages()
        if len(self.nodes) > MAX_NODES_PER_STAGE * len(stages):
            raise ValueError("DAG exceeds the stage node capacity")
        by_id, counts = {}, {stage: 0 for stage in stages}
        for node in self.nodes:
            if node.id in by_id:
                raise ValueError(f"Duplicate DAG node ID: {node.id}")
            by_id[node.id] = node
            if node.stage not in counts:
                raise ValueError(f"Invalid node stage: {node.stage}")
            counts[node.stage] += 1
            limit = DECOMPOSITION_MAX_NODES if node.stage == DECOMPOSITION_STAGE else MAX_NODES_PER_STAGE
            if counts[node.stage] > limit:
                raise ValueError(f"Stage {node.stage} exceeds {limit} nodes")
        for node in self.nodes:
            for group, other in ((node.predecessors, "predecessor"), (node.successors, "successor"),
                                 (node.dependencies, "dependency")):
                for ident in group:
                    if ident not in by_id:
                        raise ValueError(f"{node.id} references unknown {other}: {ident}")
                    if ident == node.id:
                        raise ValueError(f"{node.id} cannot reference itself")
            for predecessor in node.predecessors:
                if stages.index(self._logical_stage(by_id[predecessor])) > stages.index(self._logical_stage(node)):
                    raise ValueError("Dependency cannot point backwards across stages")
                if node.id not in by_id[predecessor].successors:
                    raise ValueError(f"Edge {predecessor}->{node.id} must be present in both directions")
            for successor in node.successors:
                if node.id not in by_id[successor].predecessors:
                    raise ValueError(f"Edge {node.id}->{successor} must be present in both directions")
            if not set(node.dependencies) <= set(node.predecessors):
                raise ValueError(f"{node.id}.dependencies must also be predecessors")
        indegree = {n.id: len(n.predecessors) for n in self.nodes}
        ready = [n.id for n in self.nodes if not indegree[n.id]]
        visited = []
        while ready:
            ident = ready.pop(0)
            visited.append(ident)
            for node in self.nodes:
                if ident in node.predecessors:
                    indegree[node.id] -= 1
                    if indegree[node.id] == 0:
                        ready.append(node.id)
        if len(visited) != len(self.nodes):
            raise ValueError("DAG contains a cycle")

    def _allocate_budgets(self):
        if len(self.nodes) > self.global_tool_budget:
            raise ValueError("Global budget is smaller than the node count")
        by_stage = {}
        for node in self.nodes:
            by_stage.setdefault(node.stage, []).append(node)
        for stage, nodes in by_stage.items():
            envelope = self.stage_budgets.get(stage, DECOMPOSITION_TOOL_BUDGET if stage == DECOMPOSITION_STAGE else 1)
            if len(nodes) > envelope and self.global_tool_budget >= GLOBAL_TOOL_BUDGET:
                raise ValueError(f"Stage {stage} budget is smaller than its node count")
            envelope = max(envelope, len(nodes))
            for node in nodes:
                node.stage_budget = envelope
                node.tool_budget = 1
            remaining = envelope - len(nodes)
            desired = [node_budget(n.flags, n.complexity, n.importance, stage_budget=envelope) for n in nodes]
            order = sorted(range(len(nodes)), key=lambda i: (-node_score(nodes[i].complexity, nodes[i].importance), nodes[i].id))
            for i in order:
                addition = min(remaining, max(0, desired[i] - 1))
                nodes[i].tool_budget += addition
                remaining -= addition
            # Unused ordinary calls remain in their stage, never in the retry pool.

    def node(self, ident):
        for node in self.nodes:
            if node.id == ident:
                return node
        raise KeyError(ident)

    def ready(self, allow_partial=False):
        # An unresolved mandatory recovery must not be bypassed by scheduling
        # an independent sibling or a later ordinary stage.
        if any(n.status in {"partial", "failed", "blocked"} and n.importance != "low"
               for n in self.nodes):
            return []
        unfinished = [n for n in self.nodes if n.status in {"pending", "running"}]
        if not unfinished:
            return []
        stages = self._stages()
        stage = min(stages.index(self._logical_stage(n)) for n in unfinished)
        in_stage = [n for n in unfinished if stages.index(self._logical_stage(n)) == stage]
        if any(n.stage == DECOMPOSITION_STAGE for n in in_stage):
            in_stage = [n for n in in_stage if n.stage == DECOMPOSITION_STAGE]
        # Retry the chosen mandatory recovery node before other ready siblings.
        in_stage.sort(key=lambda n: not bool(n.retries))
        return [node for node in in_stage if node.status == "pending" and
                all(self.node(p).status in {"completed", "decomposed"} or
                    (allow_partial and p not in node.dependencies and self.node(p).status == "partial"
                     and self.node(p).importance == "low"
                     and self.node(p).result.get("partial_advanced") is True)
                    for p in node.predecessors)]

    def _stage_budget(self, stage):
        if stage == DECOMPOSITION_STAGE:
            return DECOMPOSITION_TOOL_BUDGET
        declared = self.stage_budgets.get(stage, 1)
        allocated = max((n.stage_budget for n in self.nodes if n.stage == stage), default=declared)
        return max(declared, allocated)

    def charge(self, node_id, count=1):
        if type(count) is not int or count < 1:
            raise ValueError("Tool charge must be a positive integer")
        node = self.node(node_id)
        used = node.result.get("used_tools", 0)
        if node.status != "running":
            raise ValueError("Cannot charge a terminal node")
        attempt_used = node.result.get("attempt_used", used)
        if count > self.available(node_id):
            raise ValueError("DAG tool budget exhausted")
        node.result["used_tools"] = used + count
        node.result["attempt_used"] = attempt_used + count
        if self.uses_retry_pool(node):
            node.result["retry_used"] = node.result.get("retry_used", 0) + count
        else:
            self.stage_used[node.stage] = self.stage_used.get(node.stage, 0) + count
        self.used_tools += count
        return self.available(node_id)

    @property
    def retry_used(self):
        return sum(n.result.get("retry_used", 0) for n in self.nodes)

    def retry_remaining(self):
        return max(0, self.retry_budget - self.retry_used)

    def uses_retry_pool(self, node):
        # Older checkpoints/custom small envelopes have no separate reserve.
        return self.retry_budget > 0 and node.retries > 0

    def available(self, node_id):
        node = self.node(node_id)
        pool = (self.retry_remaining() if self.uses_retry_pool(node) else
                max(0, self._stage_budget(node.stage) - self.stage_used.get(node.stage, 0)))
        return min(self.remaining(node_id), self.remaining(), pool)

    def remaining(self, node_id=None):
        if node_id is not None:
            node = self.node(node_id)
            return max(0, node.tool_budget - node.result.get("attempt_used", node.result.get("used_tools", 0)))
        return max(0, self.global_tool_budget - self.used_tools)

    def start(self, node_id, allow_partial=False):
        node = self.node(node_id)
        if node not in self.ready(allow_partial=allow_partial) and node.status != "running":
            raise ValueError(f"Node {node_id} is not ready")
        if node.status == "pending":
            node.status = "running"
            node.attempts += 1
            node.result["attempt_used"] = 0
        return node

    def finish(self, node_id, status="completed", result=None):
        if status not in {"completed", "partial", "failed", "blocked"}:
            raise ValueError("Invalid node result status")
        node = self.node(node_id)
        if node.status != "running":
            raise ValueError("Node must be running before it can finish")
        if status == "completed" and not set(node.requirements) <= set((result or {}).get("satisfied_requirements", [])):
            raise ValueError("Node requirements not satisfied")
        node.status = status
        if isinstance(result, dict):
            used = node.result.get("used_tools", 0)
            attempt_used = node.result.get("attempt_used", used)
            call_ids = node.result.get("call_ids", [])
            retry_used = node.result.get("retry_used", 0)
            attempt_reads = node.result.get("attempt_reads", 0)
            node.result = dict(result)
            node.result["used_tools"] = used
            node.result["attempt_used"] = attempt_used
            node.result["call_ids"] = call_ids
            node.result["retry_used"] = retry_used
            node.result["attempt_reads"] = attempt_reads
        return node

    def retry_allowance(self, node_id, *, refactor=False, reduce_budget=True):
        node = self.node(node_id)
        if node.retries >= MAX_RETRIES:
            return 0
        reduction = 2 if reduce_budget and not refactor else 0
        stage_available = max(0, self._stage_budget(node.stage) - self.stage_used.get(node.stage, 0))
        pool_available = self.retry_remaining() if self.retry_budget else stage_available
        return max(0, min(node.tool_budget - reduction, pool_available, self.remaining()))

    def recovery_options(self, node_id):
        node = self.node(node_id)
        if node.status not in {"partial", "failed", "blocked"}:
            return {}
        options = {}
        allowance = self.retry_allowance(node_id)
        if allowance:
            options["retry"] = allowance
        if not self.decomposition_used and node.stage != DECOMPOSITION_STAGE and self.remaining() >= 2:
            options["decompose"] = min(DECOMPOSITION_TOOL_BUDGET, self.remaining())
        return options

    def retry(self, node_id, *, refactor=False, reduce_budget=True):
        """Continue from a checkpoint with the same or a smaller allowance."""
        node = self.node(node_id)
        if node.status not in {"partial", "failed", "blocked"}:
            raise ValueError("Only an unfinished node can be retried")
        if node.retries >= MAX_RETRIES:
            raise ValueError("Retry limit reached")
        used = node.result.get("used_tools", 0)
        allowance = self.retry_allowance(node_id, refactor=refactor, reduce_budget=reduce_budget)
        if allowance < 1:
            raise ValueError("Insufficient budget for retry")
        node.checkpoint = dict(node.result)
        node.checkpoint["used_tools"] = used
        node.tool_budget = allowance
        node.result["attempt_used"] = 0
        node.result["attempt_reads"] = 0
        if refactor and "refactor" not in node.flags:
            node.flags.append("refactor")
        node.retries += 1
        node.status = "pending"
        node.result.pop("decision", None)
        node.result.pop("partial_advanced", None)
        node.result.pop("completion_grace", None)
        node.result.pop("completion_validation_open", None)
        node.result.pop("completion_validation_reason", None)
        node.result.pop("completion_rejections", None)
        self.revision += 1
        return node

    def recover_partial(self, node_id, *, children=None):
        """Enforce recovery; strategy selection belongs to the model."""
        node = self.node(node_id)
        if node.status not in {"partial", "failed", "blocked"}:
            raise ValueError("Node is not unfinished")
        if node.importance == "low" and node.status == "partial":
            node.result["partial_advanced"] = True
            node.result["decision"] = "advance"
            self.revision += 1
            return {"decision": "advance", "node": node.to_dict(),
                    "ready": [n.id for n in self.ready(allow_partial=True)]}
        options = self.recovery_options(node_id)
        if children is not None:
            if "decompose" not in options:
                raise ValueError("Decomposition is unavailable")
            return {"decision": "decompose", "children": [n.to_dict() for n in self.decompose(node_id, children)]}
        decision = "recover" if options else "hold"
        node.result["decision"] = decision
        node.result.pop("partial_advanced", None)
        self.revision += 1
        return {"decision": decision, "options": options, "node": node.to_dict(), "ready": []}

    def decompose(self, node_id, children):
        """Perform the DAG's only decomposition in a dedicated 20-call stage."""
        if self.decomposition_used:
            raise ValueError("Only one decomposition is allowed per DAG")
        parent = self.node(node_id)
        if parent.status not in {"partial", "failed", "blocked", "running"}:
            raise ValueError("Only an unfinished node can be decomposed")
        if not isinstance(children, list) or not 1 <= len(children) <= DECOMPOSITION_MAX_NODES:
            raise ValueError("Decomposition requires 1–3 child nodes")
        working = copy.deepcopy(self.nodes)
        by_id = {node.id: node for node in working}
        parent = by_id[node_id]
        old_successors = list(parent.successors)
        new_nodes = []
        for raw in children:
            if not isinstance(raw, dict) or set(raw) - {"id", "stage", "task", "flags", "complexity", "importance", "requirements", "predecessors", "successors"}:
                raise ValueError("Invalid decomposition child fields")
            item = dict(raw)
            if IMPORTANCE_WEIGHT.get(item.get("importance", "medium"), 0) < IMPORTANCE_WEIGHT[parent.importance]:
                item["importance"] = parent.importance
            item["parent_id"] = node_id
            item["stage"] = DECOMPOSITION_STAGE
            item["predecessors"] = list(parent.predecessors)
            item["successors"] = []
            item["dependencies"] = list(parent.dependencies)
            child = DAGNode.from_dict(item)
            if child.id in by_id or any(child.id == n.id for n in new_nodes):
                raise ValueError(f"Duplicate child node ID: {child.id}")
            new_nodes.append(child)
            by_id[child.id] = child
        # Preserve the parent's requirements collectively across its children.
        covered = {req for child in new_nodes for req in child.requirements}
        new_nodes[0].requirements.extend(req for req in parent.requirements if req not in covered)
        parent.status = "decomposed"
        parent.decompositions += 1
        parent.result["decision"] = "decompose"
        parent.successors = []
        for successor in old_successors:
            succ = by_id[successor]
            succ.predecessors = [p for p in succ.predecessors if p != node_id]
            if node_id in succ.dependencies:
                succ.dependencies.remove(node_id)
                succ.dependencies.extend(child.id for child in new_nodes)
            for child in new_nodes:
                if child.id not in succ.predecessors:
                    succ.predecessors.append(child.id)
                if successor not in child.successors:
                    child.successors.append(successor)
        # Keep incoming edges to the terminal provenance parent; children also
        # inherit them. DAGPlan._normalize_edges supplies reverse edges.
        old_budgets = dict(self.stage_budgets)
        old_budgets[DECOMPOSITION_STAGE] = DECOMPOSITION_TOOL_BUDGET
        order = list(self._stages())
        if DECOMPOSITION_STAGE not in order:
            order.insert(order.index(parent.stage), DECOMPOSITION_STAGE)
        specs = copy.deepcopy(self.stage_specs)
        specs.append({"id": DECOMPOSITION_STAGE, "title": "Decomposition",
                      "phase": PHASE_FOR_STAGE.get(parent.stage, "implement"), "priority": 0,
                      "budget": DECOMPOSITION_TOOL_BUDGET, "parent_stage": parent.stage})
        combined = DAGPlan(nodes=working + new_nodes, global_tool_budget=self.global_tool_budget,
                           used_tools=self.used_tools, revision=self.revision,
                           routing_points=self.routing_points, restore=True,
                           stage_budgets=old_budgets, decomposition_used=True,
                           stage_order=order, stage_specs=specs, stage_used=self.stage_used,
                           retry_budget=self.retry_budget)
        children_allocated = [n for n in combined.nodes if n.stage == DECOMPOSITION_STAGE]
        for child in children_allocated:
            child.stage_budget = DECOMPOSITION_TOOL_BUDGET
            child.tool_budget = 1
        remaining = DECOMPOSITION_TOOL_BUDGET - len(children_allocated)
        desired = [node_budget(n.flags, n.complexity, n.importance,
                               stage_budget=DECOMPOSITION_TOOL_BUDGET) for n in children_allocated]
        order = sorted(range(len(children_allocated)),
                       key=lambda i: (-node_score(children_allocated[i].complexity, children_allocated[i].importance), children_allocated[i].id))
        for i in order:
            addition = min(remaining, max(0, desired[i] - 1))
            children_allocated[i].tool_budget += addition
            remaining -= addition
        self.nodes = combined.nodes
        self.stage_budgets = combined.stage_budgets
        self.stage_order = combined.stage_order
        self.stage_specs = combined.stage_specs
        self.stage_used = combined.stage_used
        self.decomposition_used = True
        self.used_tools = combined.used_tools
        self.revision += 1
        return [self.node(n.id) for n in new_nodes]

    def to_dict(self):
        return {"stages": list(self._stages()), "global_tool_budget": self.global_tool_budget,
                "stage_budgets": dict(self.stage_budgets), "decomposition_used": self.decomposition_used,
                "stage_order": list(self._stages()), "stage_specs": copy.deepcopy(self.stage_specs),
                "stage_used": dict(self.stage_used), "used_tools": self.used_tools,
                "remaining_tools": self.remaining(), "routing_points": self.routing_points,
                "retry_budget": self.retry_budget, "retry_used": self.retry_used,
                "retry_remaining": self.retry_remaining(),
                "stage_retry_used": {stage: self.stage_usage(stage)[1] for stage in self._stages()},
                "max_nodes_per_stage": MAX_NODES_PER_STAGE,
                "nodes": [n.to_dict() for n in self.nodes], "revision": self.revision,
                "edges": [{"from": p, "to": n.id} for n in self.nodes for p in n.predecessors]}

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("Invalid persisted DAG")
        allowed = {"nodes", "global_tool_budget", "used_tools", "revision", "routing_points",
                   "stages", "remaining_tools", "max_nodes_per_stage","stage_budgets", 
                   "decomposition_used", "stage_order", "stage_specs", "stage_used",
                   "retry_budget", "retry_used", "retry_remaining", "stage_retry_used", "edges"}
        if set(raw) - allowed:
            raise ValueError("Invalid persisted DAG fields: " + ", ".join(sorted(set(raw) - allowed)))
        nodes = [DAGNode.from_dict(item) for item in raw.get("nodes", [])]
        decomposition = raw.get("decomposition_used", False) or any(n.stage == DECOMPOSITION_STAGE for n in nodes)
        expected = list(raw.get("stage_order") or (ALL_STAGES if decomposition else STAGES))
        if raw.get("stages", expected) != expected:
            raise ValueError("Persisted DAG stages do not match the canonical stages")
        if raw.get("routing_points", ROUTING_POINTS) != ROUTING_POINTS:
            raise ValueError("The existing 20-point routing budget is immutable")
        plan = cls(nodes=nodes, global_tool_budget=raw.get("global_tool_budget", GLOBAL_TOOL_BUDGET),
                   used_tools=raw.get("used_tools", 0), revision=raw.get("revision", 0),
                   routing_points=raw.get("routing_points", ROUTING_POINTS), restore=True,
                   stage_budgets=raw.get("stage_budgets", {}), decomposition_used=decomposition,
                   stage_order=raw.get("stage_order", []), stage_specs=raw.get("stage_specs", []),
                   stage_used=raw.get("stage_used", {}), retry_budget=raw.get("retry_budget", 0))
        if "edges" in raw and raw["edges"] != plan.to_dict()["edges"]:
            raise ValueError("Persisted explicit edges do not match restored DAG nodes")
        return plan


def build_dag(raw, *, global_tool_budget=DAG_GLOBAL_TOOL_BUDGET, stage_budgets=None, stage_order=None, stage_specs=None):
    """Build a DAG, accepting explicit stages or the legacy nodes-only form."""
    explicit_stages = isinstance(raw, dict) and "stages" in raw
    if isinstance(raw, dict):
        global_tool_budget = raw.get("global_tool_budget", global_tool_budget)
        stage_budgets = raw.get("stage_budgets", stage_budgets)
        stage_order = raw.get("stage_order", stage_order)
        stage_specs = raw.get("stages", stage_specs)
        raw = raw.get("nodes", [])
    if not isinstance(raw, list):
        raise ValueError("DAG nodes must be a list")
    allowed_node_fields = {"id", "stage", "task", "predecessors", "flags", "complexity", "importance", "requirements"}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each DAG node must be an object")
        if explicit_stages and set(item) - allowed_node_fields:
            raise ValueError("Model DAG nodes may only use canonical fields")
        if explicit_stages and ("predecessors" not in item or not isinstance(item["predecessors"], list)):
            raise ValueError("Every DAG node must explicitly declare predecessors ([] for roots)")
        if set(item) & {"status", "attempts", "retries", "decompositions", "result", "parent_id", "remaining_budget", "stage_budget", "checkpoint", "score"}:
            raise ValueError("Runtime DAG fields are backend-owned")
    if explicit_stages:
        if not isinstance(stage_specs, list) or not MIN_DAG_STAGES <= len(stage_specs) <= MAX_DAG_STAGES:
            raise ValueError("DAG stages must contain 2–4 stage declarations")
        ids = [item.get("id") for item in stage_specs if isinstance(item, dict)]
        if len(ids) != len(stage_specs) or len(set(ids)) != len(ids) or any(i not in STAGES for i in ids):
            raise ValueError("DAG stage IDs must be unique canonical stages")
        if any(item.get("stage") not in ids for item in raw):
            raise ValueError("Every DAG node must reference a declared stage")
        stage_order = ids
        # Stage declarations use the same priority/phase budget rules as steps.
        from adaptive_routing.task_plan import make_stages
        try:
            made = make_stages(stage_specs, minimum=2, maximum=min(DAG_NORMAL_TOOL_BUDGET, global_tool_budget - DECOMPOSITION_TOOL_BUDGET))
        except ValueError:
            made = make_stages(stage_specs, minimum=2, maximum=global_tool_budget)
        stage_budgets = {item["id"]: item["budget"] for item in made}
        stage_specs = made
    return DAGPlan([DAGNode.from_dict(item) for item in raw], global_tool_budget=global_tool_budget,
                   stage_budgets=stage_budgets or default_stage_budgets(), stage_order=stage_order or [],
                   stage_specs=stage_specs or [])


def stages_for_task():
    return [{"id": stage, "title": stage, "phase": PHASE_FOR_STAGE[stage],
             "priority": PRIORITY_FOR_STAGE[stage]} for stage in STAGES]
