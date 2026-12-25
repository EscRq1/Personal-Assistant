"""Backend-owned DAG planning and budget accounting.

The main model can describe a DAG during task initialization, but this module
owns validation and all execution decisions.  It intentionally does not import
inference, worker, or engine code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

STAGES = ("exploration", "implementation", "execution_testing", "delivery")
STAGE_ALIASES = {
    "exploration": "exploration", "explore": "exploration",
    "implementation": "implementation", "implement": "implementation",
    "execution_testing": "execution_testing", "execution/testing": "execution_testing",
    "execution-testing": "execution_testing", "testing": "execution_testing", "verify": "execution_testing",
    "delivery": "delivery", "final_delivery": "delivery", "finalize": "delivery", "final": "delivery",
}
PHASE_FOR_STAGE = {"exploration": "explore", "implementation": "implement",
                   "execution_testing": "verify", "delivery": "finalize"}
ROUTING_POINTS = 20                 # Existing AgentControl routing threshold.
GLOBAL_TOOL_BUDGET = 63             # Default DAG execution envelope.
MAX_NODES_PER_STAGE = 3
MAX_ACTIVE_FORK_WORKERS = 3
MAIN_SLOTS_PER_STAGE = 1
FORK_SLOTS_PER_STAGE = 2
FORK_CONTEXT_SIZE = 128 * 1024
RETRY_TOOL_BUDGET = 2
REFACTOR_TOOL_BUDGET = 2
MAX_NODE_TOOL_BUDGET = 30
MAX_RETRIES = 2
MAX_DECOMPOSITIONS = 2
FLAGS = frozenset({"backend_implementation", "frontend_implementation",
                   "network_ipc_implementation", "investigation", "testing",
                   "refactor", "documentation", "delivery"})
IMPLEMENTATION_FLAGS = frozenset({"backend_implementation", "frontend_implementation",
                                  "network_ipc_implementation"})
COMPLEXITY = frozenset({"low", "medium", "high"})
IMPORTANCE = frozenset({"low", "medium", "high"})
ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}")


def canonical_stage(value):
    if not isinstance(value, str) or value.strip().lower() not in STAGE_ALIASES:
        raise ValueError("stage must be exploration, implementation, execution_testing, or delivery")
    return STAGE_ALIASES[value.strip().lower()]


def _text(value, label, maximum=16000):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{label} must be a nonempty string of at most {maximum} characters")
    return value.strip()


def _strings(value, label, maximum=32):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f"{label} must be a list of at most {maximum} strings")
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item) > 2000:
            raise ValueError(f"{label} contains an invalid string")
        result.append(item.strip())
    return list(dict.fromkeys(result))


def _ident(value, label="node id"):
    value = _text(value, label, 64)
    if not ID_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def node_budget(flags, complexity="medium", importance="medium"):
    """Backend allocation derived from node flags, complexity and importance."""
    flags = frozenset(flags)
    if complexity not in COMPLEXITY or importance not in IMPORTANCE:
        raise ValueError("Invalid node complexity or importance")
    if flags - FLAGS:
        raise ValueError("Unknown node flags: " + ", ".join(sorted(flags - FLAGS)))
    value = {"low": 4, "medium": 8, "high": 14}[complexity]
    value += {"low": -1, "medium": 0, "high": 2}[importance]
    value += int(bool(flags & IMPLEMENTATION_FLAGS))
    value += int("testing" in flags)
    if "refactor" in flags:
        value = min(value, REFACTOR_TOOL_BUDGET)
    return max(1, min(MAX_NODE_TOOL_BUDGET, value))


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

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("Each DAG node must be an object")
        input_fields = {"id", "node_name", "name", "stage", "task", "description", "predecessors",
                        "successors", "flags", "complexity", "importance", "dependencies", "requirements",
                        "tool_budget", "parent_id"}
        runtime_fields = {"status", "attempts", "retries", "decompositions", "result"}
        # Derived display fields are accepted only when restoring a saved plan.
        derived_fields = {"remaining_budget"}
        if set(raw) - input_fields - runtime_fields - derived_fields:
            raise ValueError("Unknown DAG node fields: " + ", ".join(sorted(set(raw) - input_fields - runtime_fields - derived_fields)))
        ident = _ident(raw.get("id", raw.get("node_name", raw.get("name"))))
        stage = canonical_stage(raw.get("stage"))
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
        desired = node_budget(flags, complexity, importance)
        requested = raw.get("tool_budget", desired)
        if type(requested) is not int or not 1 <= requested <= MAX_NODE_TOOL_BUDGET + MAX_RETRIES * RETRY_TOOL_BUDGET:
            raise ValueError(f"{ident}.tool_budget must be between 1 and {MAX_NODE_TOOL_BUDGET}")
        # The backend ceiling is derived from flags; a model request can only reduce it.
        budget = requested if "status" in raw else min(requested, desired)
        parent = raw.get("parent_id")
        parent = None if parent is None else _ident(parent, f"{ident}.parent_id")
        node = cls(ident, stage, task, predecessors, successors, flags, complexity, importance,
                   dependencies, requirements, budget, parent_id=parent)
        if "status" in raw:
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
        return node

    def to_dict(self):
        return {"id": self.id, "node_name": self.id, "stage": self.stage, "task": self.task,
                "description": self.task, "predecessors": list(self.predecessors),
                "successors": list(self.successors), "flags": list(self.flags),
                "complexity": self.complexity, "importance": self.importance,
                "dependencies": list(self.dependencies), "requirements": list(self.requirements),
                "tool_budget": self.tool_budget, "remaining_budget": max(0, self.tool_budget - self.result.get("used_tools", 0)),
                "status": self.status, "attempts": self.attempts, "retries": self.retries,
                "decompositions": self.decompositions, "parent_id": self.parent_id,
                "result": dict(self.result)}


@dataclass
class DAGPlan:
    nodes: list[DAGNode]
    global_tool_budget: int = GLOBAL_TOOL_BUDGET
    used_tools: int = 0
    revision: int = 0
    routing_points: int = ROUTING_POINTS
    restore: bool = False

    def __post_init__(self):
        if type(self.global_tool_budget) is not int or not 1 <= self.global_tool_budget <= GLOBAL_TOOL_BUDGET:
            raise ValueError(f"global_tool_budget must be between 1 and {GLOBAL_TOOL_BUDGET}")
        if self.routing_points != ROUTING_POINTS:
            raise ValueError("The existing 20-point routing budget is immutable")
        self.nodes = list(self.nodes)
        if not self.nodes:
            raise ValueError("DAG requires at least one node")
        self._normalize_edges()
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

    def _normalize_edges(self):
        by_id = {node.id: node for node in self.nodes}
        for node in self.nodes:
            for predecessor in list(node.predecessors):
                if predecessor in by_id and node.id not in by_id[predecessor].successors:
                    by_id[predecessor].successors.append(node.id)
            for successor in list(node.successors):
                if successor in by_id and node.id not in by_id[successor].predecessors:
                    by_id[successor].predecessors.append(node.id)

    def validate(self):
        if len(self.nodes) > MAX_NODES_PER_STAGE * len(STAGES):
            raise ValueError("DAG exceeds the four-stage node capacity")
        by_id, counts = {}, {stage: 0 for stage in STAGES}
        for node in self.nodes:
            if node.id in by_id:
                raise ValueError(f"Duplicate DAG node ID: {node.id}")
            by_id[node.id] = node
            counts[node.stage] += 1
            if counts[node.stage] > MAX_NODES_PER_STAGE:
                raise ValueError(f"Stage {node.stage} exceeds {MAX_NODES_PER_STAGE} nodes")
        for node in self.nodes:
            for group, other in ((node.predecessors, "predecessor"), (node.successors, "successor"),
                                 (node.dependencies, "dependency")):
                for ident in group:
                    if ident not in by_id:
                        raise ValueError(f"{node.id} references unknown {other}: {ident}")
                    if ident == node.id:
                        raise ValueError(f"{node.id} cannot reference itself")
            for predecessor in node.predecessors:
                if STAGES.index(by_id[predecessor].stage) > STAGES.index(node.stage):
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
        desired = {n.id: node_budget(n.flags, n.complexity, n.importance) for n in self.nodes}
        for node in self.nodes:
            node.tool_budget = min(node.tool_budget, desired[node.id])
        # If the requested reservations exceed the envelope, reduce the largest
        # allocations first. Unused global calls remain available for recovery.
        while sum(n.tool_budget for n in self.nodes) > self.global_tool_budget:
            candidates = [n for n in self.nodes if n.tool_budget > 1]
            if not candidates:
                raise ValueError("Unable to allocate DAG budgets within the global envelope")
            node = max(candidates, key=lambda n: (n.tool_budget, desired[n.id], n.id))
            node.tool_budget -= 1

    def node(self, ident):
        for node in self.nodes:
            if node.id == ident:
                return node
        raise KeyError(ident)

    def ready(self, allow_partial=False):
        unfinished = [n for n in self.nodes if n.status in {"pending", "running"}]
        if not unfinished:
            return []
        stage = min(STAGES.index(n.stage) for n in unfinished)
        return [node for node in unfinished if node.status == "pending" and
                STAGES.index(node.stage) == stage and
                all(self.node(p).status in {"completed", "decomposed"} or
                    (allow_partial and p not in node.dependencies and self.node(p).status == "partial")
                    for p in node.predecessors)]

    def charge(self, node_id, count=1):
        if type(count) is not int or count < 1:
            raise ValueError("Tool charge must be a positive integer")
        node = self.node(node_id)
        used = node.result.get("used_tools", 0)
        if node.status != "running":
            raise ValueError("Cannot charge a terminal node")
        if used + count > node.tool_budget or self.used_tools + count > self.global_tool_budget:
            raise ValueError("DAG tool budget exhausted")
        node.result["used_tools"] = used + count
        self.used_tools += count
        return self.remaining(node_id)

    def remaining(self, node_id=None):
        if node_id is not None:
            node = self.node(node_id)
            return max(0, node.tool_budget - node.result.get("used_tools", 0))
        return max(0, self.global_tool_budget - self.used_tools)

    def start(self, node_id, allow_partial=False):
        node = self.node(node_id)
        if node not in self.ready(allow_partial=allow_partial) and node.status != "running":
            raise ValueError(f"Node {node_id} is not ready")
        if node.status == "pending":
            node.status = "running"
            node.attempts += 1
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
            node.result = dict(result)
            node.result["used_tools"] = used
        return node

    def retry(self, node_id, *, refactor=False):
        node = self.node(node_id)
        if node.status not in {"partial", "failed", "blocked"}:
            raise ValueError("Only an unfinished node can be retried")
        if node.retries >= MAX_RETRIES:
            raise ValueError("Retry limit reached")
        amount = REFACTOR_TOOL_BUDGET if refactor else RETRY_TOOL_BUDGET
        if self.remaining() < amount:
            raise ValueError("Insufficient global budget for retry")
        used = node.result.get("used_tools", 0)
        if node.tool_budget + amount > MAX_NODE_TOOL_BUDGET + MAX_RETRIES * RETRY_TOOL_BUDGET:
            raise ValueError("Node retry budget ceiling reached")
        node.tool_budget += amount
        if refactor and "refactor" not in node.flags:
            node.flags.append("refactor")
        node.retries += 1
        node.status = "pending"
        node.result.pop("decision", None)
        self.revision += 1
        return node

    def decompose(self, node_id, children):
        """Replace an unfinished node by child nodes and rewire its successors.

        The operation is transactional: validation runs on copies and the live
        graph is changed only after the combined graph and budgets are valid.
        """
        import copy
        parent = self.node(node_id)
        if parent.status not in {"partial", "failed", "blocked", "running"}:
            raise ValueError("Only an unfinished node can be decomposed")
        if parent.decompositions >= MAX_DECOMPOSITIONS:
            raise ValueError("Decomposition limit reached")
        if not isinstance(children, list) or not 1 <= len(children) <= MAX_NODES_PER_STAGE:
            raise ValueError("Decomposition requires 1–3 child nodes")
        working = copy.deepcopy(self.nodes)
        by_id = {node.id: node for node in working}
        parent = by_id[node_id]
        old_successors = list(parent.successors)
        for successor in old_successors:
            succ = by_id[successor]
            succ.predecessors = [p for p in succ.predecessors if p != node_id]
            if node_id in succ.dependencies:
                succ.dependencies.remove(node_id)
                succ.dependencies.extend(raw["id"] for raw in children)
        parent.successors = []
        parent.status = "decomposed"
        parent.decompositions += 1
        new_nodes = []
        for raw in children:
            item = dict(raw)
            item["parent_id"] = node_id
            item.setdefault("predecessors", [node_id])
            child = DAGNode.from_dict(item)
            if child.id in by_id or any(child.id == n.id for n in new_nodes):
                raise ValueError(f"Duplicate child node ID: {child.id}")
            if child.stage != parent.stage:
                raise ValueError("Decomposition must stay in the parent stage")
            new_nodes.append(child)
            by_id[child.id] = child
        # Children depend on the decomposed parent; old successors depend on all
        # children, never on the parent directly.
        for child in new_nodes:
            if node_id not in child.predecessors:
                child.predecessors.insert(0, node_id)
            if node_id not in parent.successors:
                parent.successors.append(child.id)
        for successor in old_successors:
            succ = by_id[successor]
            for child in new_nodes:
                if child.id not in succ.predecessors:
                    succ.predecessors.append(child.id)
                if successor not in child.successors:
                    child.successors.append(successor)
        combined = DAGPlan(working + new_nodes, self.global_tool_budget, self.used_tools, self.revision, restore=True)
        self.nodes = combined.nodes
        self.used_tools = combined.used_tools
        self.revision += 1
        return [self.node(n.id) for n in new_nodes]

    def to_dict(self):
        return {"stages": list(STAGES), "global_tool_budget": self.global_tool_budget,
                "used_tools": self.used_tools, "remaining_tools": self.remaining(),
                "routing_points": self.routing_points, "max_nodes_per_stage": MAX_NODES_PER_STAGE,
                "max_active_fork_workers": MAX_ACTIVE_FORK_WORKERS,
                "nodes": [n.to_dict() for n in self.nodes], "revision": self.revision}

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("Invalid persisted DAG")
        allowed = {"nodes", "global_tool_budget", "used_tools", "revision", "routing_points",
                   "stages", "remaining_tools", "max_nodes_per_stage", "max_active_fork_workers"}
        if set(raw) - allowed:
            raise ValueError("Invalid persisted DAG fields: " + ", ".join(sorted(set(raw) - allowed)))
        nodes = [DAGNode.from_dict(item) for item in raw.get("nodes", [])]
        if raw.get("stages", list(STAGES)) != list(STAGES):
            raise ValueError("Persisted DAG stages do not match the canonical stages")
        if raw.get("routing_points", ROUTING_POINTS) != ROUTING_POINTS:
            raise ValueError("The existing 20-point routing budget is immutable")
        return cls(nodes, raw.get("global_tool_budget", GLOBAL_TOOL_BUDGET),
                   raw.get("used_tools", 0), raw.get("revision", 0), raw.get("routing_points", ROUTING_POINTS),
                   restore=True)


def build_dag(raw, *, global_tool_budget=GLOBAL_TOOL_BUDGET):
    if isinstance(raw, dict):
        global_tool_budget = raw.get("global_tool_budget", global_tool_budget)
        raw = raw.get("nodes", [])
    if not isinstance(raw, list):
        raise ValueError("DAG nodes must be a list")
    for item in raw:
        if not isinstance(item, dict) or set(item) & {"status", "attempts", "retries", "decompositions", "result", "parent_id", "remaining_budget"}:
            raise ValueError("Runtime DAG fields are backend-owned")
    return DAGPlan([DAGNode.from_dict(item) for item in raw], global_tool_budget)


def stages_for_task():
    priorities = {"exploration": 1, "implementation": 0, "execution_testing": 2, "delivery": 3}
    return [{"id": stage, "title": stage, "phase": PHASE_FOR_STAGE[stage],
             "priority": priorities[stage]} for stage in STAGES]


DAG_SCHEMA = {
    "type": "object",
    "description": "Backend DAG plan. Use canonical node fields only; the backend derives reverse edges and tool budgets.",
    "properties": {
        "nodes": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_NODES_PER_STAGE * len(STAGES),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "pattern": "^" + ID_RE.pattern + "$"},
                    "stage": {"type": "string", "enum": list(STAGES)},
                    "task": {"type": "string", "minLength": 1, "maxLength": 16000, "pattern": "\\S"},
                    "predecessors": {"type": "array", "items": {"type": "string", "pattern": "^" + ID_RE.pattern + "$"}, "uniqueItems": True},
                    "flags": {"type": "array", "minItems": 1, "maxItems": 16,
                              "items": {"type": "string", "enum": sorted(FLAGS)}, "uniqueItems": True},
                    "complexity": {"type": "string", "enum": sorted(COMPLEXITY)},
                    "importance": {"type": "string", "enum": sorted(IMPORTANCE)},
                    "requirements": {"type": "array", "items": {"type": "string"}},
                    "dependencies": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "stage", "task", "flags"],
            },
        },
    },
    "required": ["nodes"],
    "additionalProperties": False,
}
