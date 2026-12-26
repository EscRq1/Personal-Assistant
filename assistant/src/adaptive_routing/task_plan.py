"""Backend-owned stage accounting for main-assistant tasks."""
import copy
import re

# Module policy and limits (preserve defaults unless intentionally tuning).
MIN_PLAN_STAGES = 2
MAX_PLAN_STAGES = 6
MAX_STAGE_TITLE_CHARS = 500

GLOBAL_TOOL_BUDGET = 100
BUDGETS = {0: 30, 1: 18, 2: 10, 3: 5}
PHASE_CAPS = {"explore": 18, "implement": 30, "verify": 10, "finalize": 5,
              "plan": 10, "diagnose": 18}
STAGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "description": "Stable short unique identifier"},
        "title": {"type": "string"},
        "phase": {"type": "string", "enum": list(PHASE_CAPS)},
        "priority": {"type": "integer", "enum": list(BUDGETS),
                     "description": "0=30, 1=18, 2=10, 3=5 calls; phase caps also apply"},
    }, "required": ["id", "title", "phase", "priority"],
}
PLAN_SCHEMA = {"type": "array", "items": STAGE_SCHEMA, "minItems": MIN_PLAN_STAGES, "maxItems": MAX_PLAN_STAGES}


def cap_stage_budgets(stages, maximum=GLOBAL_TOOL_BUDGET):
    """Reduce largest allocations until the plan fits the shared envelope."""
    if type(maximum) is not int or maximum < len(stages):
        raise ValueError("Global tool budget is too small for the stages")
    values = [stage["budget"] for stage in stages]
    while sum(values) > maximum:
        candidates = [i for i, value in enumerate(values) if value > 1]
        if not candidates:
            raise ValueError("Global tool budget is smaller than the stage count")
        index = max(candidates, key=lambda i: (values[i], i))
        values[index] -= 1
    for stage, value in zip(stages, values):
        stage["budget"] = value
    return stages


def make_stages(specs, *, minimum=MIN_PLAN_STAGES, maximum=GLOBAL_TOOL_BUDGET):
    if not isinstance(specs, list) or not minimum <= len(specs) <= MAX_PLAN_STAGES:
        raise ValueError(f"Provide {minimum}–6 major stages")
    result = []
    ids = set()
    for spec in specs:
        if not isinstance(spec, dict) or set(spec) != {"id", "title", "phase", "priority"}:
            raise ValueError("Each stage needs id, title, phase, priority")
        ident, title, phase, priority = (spec[k] for k in ("id", "title", "phase", "priority"))
        if not isinstance(ident, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", ident) or ident in ids:
            raise ValueError("Stage IDs must be unique short identifiers")
        if not isinstance(title, str) or not title.strip() or len(title) > MAX_STAGE_TITLE_CHARS:
            raise ValueError("Invalid stage title")
        if not isinstance(phase, str) or phase not in PHASE_CAPS or type(priority) is not int or priority not in BUDGETS:
            raise ValueError("Invalid stage phase or priority")
        ids.add(ident)
        result.append(dict(spec, title=title.strip(), budget=min(BUDGETS[priority], PHASE_CAPS[phase]),
                           calls=0, reads=0, rejections=0, call_ids=[], tool_counts={}, status="pending", note=""))
    if sum(stage["phase"] == "explore" for stage in result) > 1:
        raise ValueError("Use one major exploration stage; later stages have bounded ancillary inspection")
    return cap_stage_budgets(result, maximum)


def inspection_call(name, args):
    # Only unmistakable isolated read commands. Not a shell parser or security boundary.
    if name == "repo_inspect":
        return True
    command = args.get("command", "")
    if name not in {"sandbox_exec", "swarm_exec"} or not isinstance(command, str) or ">" in command or "`" in command or "$(" in command:
        return False
    parts = re.split(r"&&|\|\||[;|\n]", command)
    read = r"^\s*(?:rg|grep|ls|find|cat|head|tail|sed\s+-n|git\s+(?:status|log|show|ls-files|diff))\b"
    return bool(parts) and all(re.match(read, part) for part in parts if part.strip()) and bool(command.strip())


def staged_tools(tools, active_id, control_names):
    output = copy.deepcopy(tools)
    for tool in output:
        fn = tool["function"]
        if fn["name"] in control_names:
            continue
        params = fn["parameters"]
        props = params.setdefault("properties", {})
        props["stage_id"] = {"type": "string", "enum": [active_id],
                             "description": "Current execution stage; must match exactly"}
        props.setdefault("summary", {"type": "string", "description": "Why this call advances the active stage"})
        params["required"] = list(dict.fromkeys([*params.get("required", []), "stage_id", "summary"]))
    return output


def stable_task_tools(tools, control_names):
    """Describe ordinary task metadata without embedding the current stage."""
    output = copy.deepcopy(tools)
    for tool in output:
        fn = tool["function"]
        if fn["name"] in control_names:
            continue
        props = fn["parameters"].setdefault("properties", {})
        props["stage_id"] = {"type": "string", "description":
                             "Required in an active task: exact ID from the latest backend stage notice. Omit otherwise."}
        props.setdefault("summary", {"type": "string", "description":
                                     "Required in an active task: how this call advances the stage."})
    return output
