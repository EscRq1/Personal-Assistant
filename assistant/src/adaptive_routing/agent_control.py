"""Shared, request-scoped adaptive control. No inference or tool execution here."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from tools.estimate_tokens import estimate_tokens
from swarm.agent_protocol import CHECK_SCHEMA, validate_checks, with_deliverables
from resources.reasoning_capabilities import MENU_EFFORTS
from adaptive_routing.task_plan import GLOBAL_TOOL_BUDGET, PLAN_SCHEMA, cap_stage_budgets, make_stages, inspection_call, staged_tools, stable_task_tools
from adaptive_routing.dag_plan import (DAG_SCHEMA, DAGPlan, DECOMPOSITION_STAGE, DECOMPOSITION_TOOL_BUDGET,
                                       DAG_NORMAL_TOOL_BUDGET, DAG_GLOBAL_TOOL_BUDGET, DAG_RETRY_TOOL_BUDGET,
                                       build_dag, stages_for_task)
from adaptive_routing.routing_intent import WEIGHTS as ROUTING_WEIGHTS, routing_intent

MIN_REASONING_TOKENS = 256
INITIAL_HARD_TOKENS = 4096
INITIAL_QUESTION_TOKENS = 1024
INITIAL_DEFAULT_TOKENS = 2048
STAGNATION_REASONING_TOKENS = 3072
LONG_TASK_REASONING_BONUS = 1024
STRUCTURED_FINAL_REASONING_TOKENS = 2048
REASONING_GROWTH_TRIGGER = 0.9
REASONING_GROWTH_MULTIPLIER = 1.5
REASONING_GROWTH_INCREMENT = 512
REASONING_SHRINK_TRIGGER = 0.25
NEAR_LIMIT_REMAINING_CALLS = 3
NEAR_LIMIT_MULTIPLIER = 1.2
ROUTINE_RESULT_REASONING_TOKENS = 512
SHORT_OBSERVATION_CHARS = 1500

# Module policy and limits (preserve defaults unless intentionally tuning).
TASK_TEXT_CHARS = 2000
TASK_LIST_ITEMS = 24
OBSERVED_PATH_CHARS = 1024
MAX_OBSERVED_PATHS = 128
SMOKE_PROMPT_CHARS = 240
IMPLEMENTATION_PROMPT_CHARS = 200
MIN_ACTION_SIGNALS = 3
LONG_OBJECTIVE_CHARS = 600
ROUTINE_OBJECTIVE_CHARS = 100
RECOVERY_REASONING_BUDGET = 6144
NOTICE_MIN_ROUNDS = 2
MAX_EVIDENCE_FILE_BYTES = 2000000
MAX_STAGE_SUMMARY_CHARS = 500
MAX_ANCILLARY_READS = 3
MAX_RECOVERY_REJECTIONS = 5
MAX_PENALIZED_STAGES = 3
MAX_PLAN_STAGES = 6
MAX_MANUAL_CHECKPOINTS_PER_STAGE = 3
CONTEXT_RESERVE_TOKENS = 4096
MAX_TASK_EVENTS = 128
MIN_RECOVERY_CHILDREN = 2
MAX_RECOVERY_CHILDREN = 3

log = logging.getLogger(__name__)
_journal_lock = threading.RLock()
_context_aliases = {}
EFFORTS = MENU_EFFORTS
LEVELS = {"routine": 384, "explore": 1024, "implement": 2304,
          "diagnose": 4096, "recover": 6144, "plan": 4096,
          "verify": 1024, "finalize": 1536}
MAX_REASONING_BUDGET = 8192
COMPLETION_VALIDATION_ATTEMPTS = 3
MAX_ARGUMENT_REJECTIONS = 5
DIAGNOSTIC_RESULT_REASONING_TOKENS = 1536
RECENT_EVIDENCE_IDS = 6
LATEST_EVIDENCE_ALIAS = "latest_successful"


class TaskArgumentError(ValueError):
    """Correctable control/dispatch arguments, not execution failure."""

CONTROL_NAMES = {"begin_task", "update_task", "complete_task", "task_checkpoint",
                 "marked_current_stage_done", "marked_current_stage_partial", "retry_node", "decompose_node", "stop_task", "resume_task", "cancel_task"}
# Routing evidence is intentionally separate from health/progress counters.
# Delegation, routine actions, research and permission prompts are zero-weight.

META = CONTROL_NAMES | {"resource_status", "inspect_previous_task_cache", "report_progress", "finish_task", "workers_status",
                       "peer_assignment", "ask_worker", "reply_worker", "worker_messages"}


def obj_schema(name, description, properties, required=(), **parameter_keywords):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(required), "additionalProperties": False,
                           **parameter_keywords}}}

STR = {"type": "string"}

STRINGS = {"type": "array", "items": STR}

TASK_TOOLS = [
    obj_schema("begin_task", "Optional structured execution for genuinely large workloads with a concrete "
               "deliverable requiring several distinct implementation/verification stages. Default to normal tool use. "
               "Do not initialize for questions, research, small edits, quick experiments, agent spawning, delegation, "
               "or capability smoke tests; multiple calls or workers alone are not enough. If uncertain, work normally "
               "and initialize later if complexity becomes evident. If required by the backend, call once. Choose ONE "
               "planning mode: (a) sequential stages via `steps` — 2–6 ordered major stages, each with a unique ID, "
               "title, phase and priority (Priority 0=30, 1=18, 2=10, 3=5; phase caps apply); or (b) a dependency "
               "DAG via `dag` — first declare `stages` with id, title, phase and priority, then declare `nodes` "
               "that reference those stages and use explicit predecessors. The backend assigns stage and node "
               "tool budgets, schedules nodes sequentially, and controls retries/decomposition. Sequential tasks have "
               f"{GLOBAL_TOOL_BUDGET} calls; DAG tasks have {DAG_GLOBAL_TOOL_BUDGET} aggregate calls "
               f"({DAG_NORMAL_TOOL_BUDGET} ordinary, {DECOMPOSITION_TOOL_BUDGET} decomposition, "
               f"{DAG_RETRY_TOOL_BUDGET} shared retry reserve). Provide `steps` OR `dag`, never both. Use concise action-oriented stage titles and node task descriptions; these label the work timeline. Declare output file deliverables when applicable. Reuse existing work.",
               {"objective": STR, "steps": PLAN_SCHEMA, "dag": DAG_SCHEMA, "success_criteria": STRINGS,
                "acceptance": {"type": "array", "items": CHECK_SCHEMA},
                "deliverables": {"type": "array", "items": {"type": "string"},
                                 "description": "Required nonempty regular output files in /workspace (relative paths). Declare when task requests files; included in the eight-check cap."}}, ("objective", "success_criteria"),
               oneOf=[{"required": ["steps"]}, {"required": ["dag"]}]),
    obj_schema("update_task", "Only after an explicit user append or resuming on a new turn. "
               "Replace pending stages only; current and previous stages and budgets are immutable.",
               {"objective": STR, "steps": PLAN_SCHEMA | {"minItems": 0}, "success_criteria": STRINGS,
                "acceptance": {"type": "array", "items": CHECK_SCHEMA}}, ()),
    obj_schema("task_checkpoint", "Save an in-stage milestone, evidence and next action without advancing.",
               {"stage_id": STR, "summary": STR, "next_action": STR, "evidence_ids": STRINGS},
               ("stage_id", "summary", "next_action")),
    obj_schema("marked_current_stage_done", "Mark the current stage done and automatically checkpoint/advance. "
               "Provide evidence_ids (use the single string latest_successful in the array to reference the latest successful current-attempt receipt, or exact IDs; [] only for a no-tool stage). For DAG tasks complete only the active node, with node_id and satisfied_requirements.",
               {"stage_id": STR, "summary": STR, "evidence_ids": STRINGS, "node_id": STR, "satisfied_requirements": STRINGS}, ("stage_id", "summary", "evidence_ids")),
    obj_schema("marked_current_stage_partial", "Report unfinished work honestly. Sequential execution advances as forced_partial; DAG execution applies importance-based recovery to the active node. No extra ordinary calls are granted.",
               {"stage_id": STR, "summary": STR, "node_id": STR}, ("stage_id", "summary")),
    obj_schema("retry_node", "Choose a normal retry when backend requires node recovery and lists retry as available. Shares the retry reserve; allowance is assigned by the backend.",
               {"node_id": STR, "stage_id": STR, "summary": STR}, ("node_id",)),
    obj_schema("decompose_node", "Choose decomposition only when backend requires node recovery and lists decomposition as available. Supply 2–3 child tasks; backend assigns budgets, inherits dependencies and preserves importance. stage_id and summary are optional metadata.",
               {"node_id": STR, "stage_id": STR, "summary": STR, "children": {"type": "array", "minItems": MIN_RECOVERY_CHILDREN, "maxItems": MAX_RECOVERY_CHILDREN,
                "items": {**DAG_SCHEMA["properties"]["nodes"]["items"],
                          "properties": {k: v for k, v in DAG_SCHEMA["properties"]["nodes"]["items"]["properties"].items() if k not in {"stage", "predecessors"}},
                          "required": ["id", "task", "flags"]}}}, ("node_id", "children")),
    obj_schema("stop_task", "Pause the task without resetting its stages or budgets.", {"reason": STR}, ("reason",)),
    obj_schema("resume_task", "Resume the latest unfinished task in this chat ONLY when the user requests continuation.",
               {}, ()),
    obj_schema("cancel_task", "Request early cancellation. The user must approve; denial leaves task running.",
               {"reason": STR}, ("reason",)),
    obj_schema("complete_task", "Legacy final reporting. Cannot bypass the stage plan or its automatic completion.",
               {"status": {"type": "string", "enum": ["completed", "partial", "blocked"]},
                "evidence_ids": STRINGS, "summary": STR}, ("status", "summary")),
]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def decoded(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


@dataclass(frozen=True)
class Thresholds:
    routing_score: int = 20
    routing_advisory_score: int = 10
    routing_inspection_streak: int = 5
    routing_mixed_bonus: int = 5
    routing_window: int = 12
    rounds: int = 5
    calls: int = 8
    generated: int = 6000
    failures: int = 2
    repeated: int = 2
    no_progress: int = 4
    stop_no_progress: int = 8
    distinct_paths: int = 6
    elapsed: int = 180
    planned_failure_warning: int = 3
    planned_failure_limit: int = 5


def bounded_text(value, size=TASK_TEXT_CHARS):
    if not isinstance(value, str) or len(value) > size:
        raise ValueError("Invalid task text")
    return value.strip()


def bounded_list(value):
    if not isinstance(value, list) or len(value) > TASK_LIST_ITEMS:
        raise ValueError("Expected at most 24 task items")
    return [bounded_text(v) for v in value]


class AgentControl:
    def __init__(self, objective, *, worker=False, journal=None, thresholds=None, context_id=None, event_sink=None, routing_enabled=True, defer_final_acceptance=False):
        self.id = Path(journal).stem if journal and not worker else uuid.uuid4().hex
        self.worker = worker
        self.routing_enabled = routing_enabled
        self.defer_final_acceptance = defer_final_acceptance and not worker
        self.routing_advised = False
        self.routing_penalty = None
        self.successful_inspections = 0
        self.event_sink = event_sink
        self.context_id = context_id
        self.observed_paths = set()
        self.last_policy = None
        self.fixed_effort = None
        self.effort_pinned = False
        self.fixed_thinking = True
        self.last_budget_phase = None
        self.last_reasoning_tokens = None
        self.effort_capabilities = None
        self.effective_effort_ceiling = None
        self.context_estimate = 0
        self.thresholds = thresholds or Thresholds()
        self.objective = str(objective)[:16000]
        self.mode = "structured" if worker else "direct"
        self.phase = "initial"
        self.plan, self.criteria, self.findings, self.blockers, self.completed_steps = [], [], [], [], []
        self.current_step = ""
        self.acceptance, self.verification_results = [], []
        self.finalized = False
        self.task_declared = worker
        self.task_origin = "worker" if worker else None
        self.rounds = self.calls = self.generated = self.failures = self.consecutive_failures = 0
        self.usage_rounds = 0
        self.last_prompt_tokens = self.cached_tokens = None
        self.last_progress_round = 0
        self.last_short_inspection = False
        self.last_diagnostic_result = False
        self.started = time.monotonic()
        self.flags = set()
        self.active_flags = set()
        self.events = deque(maxlen=MAX_TASK_EVENTS)
        self.call_counts = Counter()
        self.routing_counts = Counter()
        self.routing_intent_counts = Counter()
        self.routing_recent = deque(maxlen=self.thresholds.routing_window)
        self.result_counts = Counter()
        self.outcomes = {}
        self.seen = set()
        self.last_notice = None
        self.last_signal_round = -10
        self.revision = 0
        self.completion = None
        self.verified = False
        self.journal = Path(journal) if journal else None
        self.current_round_chars = 0
        self.current_usage = None
        self.resumed_from = None
        self.stages = []
        self.stage_index = 0
        self.dag = None
        self.milestones = []
        self.task_status = "inactive"
        self.plan_update_allowed = False
        self.cancel_requested_revision = None
        self.stage_notice_signature = None
        self.logical_task_id = self.id
        self.route_initial()

    def snapshot(self):
        self._sync_dag_usage()
        # This is a heuristic health indicator, NOT a calibrated probability of correctness.
        confidence = max(0, min(100, 90 - 12 * self.consecutive_failures
                                 - 8 * len(self.active_flags & {"repeated_action", "repeated_observation", "stagnation"})
                                 - 20 * ("acceptance_failed" in self.active_flags)
                                 - 10 * ("inference_failed" in self.active_flags)
                                 - 5 * len(self.active_flags & {"tool_timeout", "context_pressure", "tool_output_truncated", "unverified_completion"})
                                 + (10 if self.verified else 0)))
        admitted = {i for stage in self.stages for i in stage["call_ids"]}
        # Keep all admitted receipts for resumed completion validation, not just
        # the most recent routing observations (bounded by the task call cap).
        saved_outcomes = {i: value for i, value in self.outcomes.items() if i in admitted}
        saved_outcomes.update(dict(list(self.outcomes.items())[-64:]))
        return dict(id=self.id, context_id=self.context_id, resumed_from=self.resumed_from, last_policy=self.last_policy,
                    reasoning_capabilities=self.effort_capabilities, effective_effort_ceiling=self.effective_effort_ceiling,
                    context_estimate=self.context_estimate, observed_paths=sorted(self.observed_paths), mode=self.mode, phase=self.phase, objective=self.objective,
                    revision=self.revision, task_declared=self.task_declared, task_origin=self.task_origin,
                    routing=self.routing_snapshot(), plan=self.plan,
                    dag=self.dag.to_dict() if self.dag is not None else None,
                    stages=self.stages, stage_index=self.stage_index, task_status=self.task_status, logical_task_id=self.logical_task_id,
                    milestones=self.milestones, plan_update_allowed=self.plan_update_allowed, criteria=self.criteria, current_step=self.current_step,
                    acceptance=self.acceptance, verification_results=self.verification_results, finalized=self.finalized,
                    findings=self.findings, blockers=self.blockers, completed_steps=self.completed_steps,
                    rounds=self.rounds, tool_calls=self.calls, generated_tokens=self.generated,
                    measured_usage_rounds=self.usage_rounds, prompt_tokens=self.last_prompt_tokens,
                    cached_tokens=self.cached_tokens, failures=self.failures,
                    consecutive_failures=self.consecutive_failures, flags=sorted(self.flags),
                    active_flags=sorted(self.active_flags), health_score=confidence,
                    last_progress_round=self.last_progress_round, elapsed_seconds=round(time.monotonic()-self.started, 2),
                    outcomes=saved_outcomes, completion=self.completion,
                    verified=self.verified,
                    events=list(self.events))

    def checkpoint(self, *, force=False):
        if self.journal is None or (self.mode == "direct" and not force):
            return
        try:
            with _journal_lock:
                self.context_id = _context_aliases.get(self.context_id, self.context_id)
                atomic_json(self.journal, self.snapshot())
        except OSError:
            log.warning("Adaptive task checkpoint failed", exc_info=True)

    def flag(self, name):
        if name not in self.active_flags:
            self.events.append({"round": self.rounds, "signal": name})
        self.flags.add(name)
        self.active_flags.add(name)

    def revised(self, text):
        self.last_reasoning_tokens = None
        self.last_budget_phase = None
        self.revision += 1
        terminal = self.task_status in {"completed", "partial", "cancelled", "checking"}
        # An append after closure is a fresh objective, not a reason to recreate the old plan.
        self.objective = (text if terminal else self.objective + "\nUser update: " + text)[-16000:]
        self.routing_counts.clear()
        self.routing_intent_counts.clear()
        self.routing_recent.clear()
        self.routing_advised = False
        self.routing_penalty = None
        self.successful_inspections = 0
        self.active_flags.clear()
        self.consecutive_failures = 0
        self.last_short_inspection = False
        self.last_diagnostic_result = False
        self.last_progress_round = self.rounds
        if self.task_status in {"active", "paused"}:
            if self.task_status == "paused":
                self.task_status, self.completion = "active", None
            if self.active_stage():
                self.active_stage()["argument_rejections"] = 0
            self.plan_update_allowed = True
            self.verified = False
        else:
            if terminal and self.journal:
                self.journal = self.journal.with_name(uuid.uuid4().hex + ".json")
                self.id = self.journal.stem
                self.logical_task_id = self.id
            self.task_declared = False
            self.task_origin = None
            self.task_status = "inactive"
            self.stages, self.plan, self.milestones = [], [], []
            self.stage_index = 0
            self.criteria, self.completed_steps = [], []
            self.acceptance, self.verification_results = [], []
            self.completion, self.verified = None, False
            self.mode, self.phase = "direct", "initial"
            self.plan_update_allowed = False
            self.stage_notice_signature = None
        self.flag("user_update")
        self.route_initial()
        self.checkpoint()

    def begin_round(self):
        self.rounds += 1
        self.current_usage = None
        self.current_round_chars = 0

    def count_delta(self, value):
        if value:
            self.current_round_chars += len(value) if isinstance(value, str) else len(canonical(value))

    def usage(self, value):
        if isinstance(value, dict):
            self.current_usage = value
            self.last_prompt_tokens = value.get("prompt_tokens", self.last_prompt_tokens)
            details = value.get("prompt_tokens_details") or {}
            if not isinstance(details, dict):
                details = {}
            self.cached_tokens = details.get("cached_tokens", value.get("cached_tokens", self.cached_tokens))

    def end_round(self, message=None):
        details = (self.current_usage or {}).get("completion_tokens_details") or {}
        measured = details.get("reasoning_tokens") if isinstance(details, dict) else None
        if measured is None:
            measured = (self.current_usage or {}).get("reasoning_tokens")
        self.last_reasoning_tokens = measured if type(measured) is int and measured >= 0 else None
        count = (self.current_usage or {}).get("completion_tokens")
        if type(count) is int and count >= 0:
            self.generated += count
            self.usage_rounds += 1
        else:
            self.generated += max(0, estimate_tokens(message) if message is not None else
                                  (self.current_round_chars + 2) // 3)
        self.evaluate()
        self.checkpoint()

    def observe(self, name, call_id, args, value):
        if call_id in self.seen:
            return
        self.seen.add(call_id)
        self.calls += 1
        if self.mode == "direct":
            self.mode = "lightweight"
        args = decoded(args)
        obj = decoded(value)
        d = obj if isinstance(obj, dict) else {}
        args = args if isinstance(args, dict) else {"raw": str(args)}
        signature = digest([name, {k: v for k, v in args.items() if k not in {"summary", "stage_id"}}])
        outcome = digest(obj)
        code = d.get("exit_code", d.get("returncode"))
        status = d.get("status")
        status = status if isinstance(status, str) else ""
        cancelled = bool(d.get("cancelled")) or status == "cancelled"
        denied = status in {"denied", "declined", "not_executed", "expired"} or d.get("approved") is False
        nested = d.get("results", [])
        partial = isinstance(nested, list) and any(isinstance(i, dict) and i.get("error") for i in nested)
        failed = bool(d.get("error")) or (type(code) is int and code != 0) or status in {"failed", "error", "timeout"} or bool(d.get("timed_out")) or partial
        failure = failed and not cancelled and not denied
        self.last_diagnostic_result = name == "resource_status" and not (failed or cancelled or denied)
        if name not in META:
            self.last_short_inspection = (not failed and not cancelled and not denied
                                          and routing_intent(name, args) == "inspection"
                                          and len(str(value)) <= SHORT_OBSERVATION_CHARS)
        # Capture the pre-task state once, before the same scoring operation used
        # by the routing gate. A batch may cross the threshold partway through.
        feedback = (self.routing_enabled and not self.worker and not self.task_declared and
                    self.task_status == "inactive" and
                    (self.mode == "lightweight" or "auto_escalated" in self.active_flags))
        routing_before = self.routing_snapshot() if feedback else None
        intent = None
        # Count actual attempted tool operations, not merely requests rejected by the
        # dispatch gate, approval denials or cancellation. Failed real executions still
        # carry complexity evidence. Meta tools never increase routing score.
        rejected = d.get("error") in ("invalid_arguments", "invalid_control_arguments",
                                     "task_control_failed", "task_argument_error", "unknown_tool") if isinstance(d.get("error"), str) else False
        if self.routing_enabled and name not in META and not cancelled and not denied and not rejected:
            intent = routing_intent(name, args)
            self.routing_recent.append((name, intent))
            self.routing_counts[name] += 1
            self.routing_intent_counts[intent] += 1
            if feedback and intent == "inspection" and not failure:
                self.successful_inspections += 1
        if name not in META and d.get("error") != "task_argument_error":
            for key in ("path", "paths", "file", "files"):
                paths = args.get(key, [])
                if isinstance(paths, str):
                    paths = [paths]
                if isinstance(paths, list):
                    self.observed_paths.update(p[:OBSERVED_PATH_CHARS] for p in paths if isinstance(p, str) and len(self.observed_paths) < MAX_OBSERVED_PATHS)
            if self.completion is not None and self.task_status == "inactive":
                self.completion = None
                self.verified = False
                self.verification_results = []
            self.call_counts[signature] += 1
            self.result_counts[(signature, outcome)] += 1
            repeat = self.call_counts[signature] >= self.thresholds.repeated
            same = self.result_counts[(signature, outcome)] >= self.thresholds.repeated
            if repeat:
                self.flag("repeated_action")
            if same:
                self.flag("repeated_observation")
            if failure:
                self.failures += 1
                self.consecutive_failures += 1
                self.flag("tool_failed")
                if name in {"sandbox_exec", "swarm_exec"}:
                    self.flag("sandbox_exec_failed")
                if name == "repo_inspect":
                    self.flag("repo_inspect_failed")
                if d.get("timed_out") or status == "timeout":
                    self.flag("tool_timeout")
                if d.get("stdout_truncated") or d.get("stderr_truncated"):
                    self.flag("tool_output_truncated")
                self.phase = "diagnose"
            elif cancelled or denied:
                self.flag("tool_cancelled" if cancelled else "approval_denied")
                self.phase = "plan"
            else:
                self.consecutive_failures = 0
                self.active_flags.difference_update({"tool_failed", "sandbox_exec_failed", "repo_inspect_failed",
                                                      "tool_timeout", "consecutive_failures"})
                if not same:
                    self.last_progress_round = self.rounds
                    self.active_flags.difference_update({"repeated_action", "repeated_observation", "stagnation"})
                self.phase = ("explore" if name in {"repo_inspect", "web_call", "memory_call", "search_current_chat"}
                              else "routine" if name.startswith("desktop_") or name.startswith("ask_")
                              else "implement")
            # Command text is only a phase hint; never a permission or correctness decision.
            if name in {"sandbox_exec", "swarm_exec"} and not failure and not denied and not cancelled:
                command = str(args.get("command", "")).strip()
                if command.startswith(("pytest", "python -m pytest", "python -m unittest", "npm test",
                                       "make test", "cargo test", "go test")):
                    self.phase = "verify"
                elif command.startswith(("rg ", "grep ", "ls ", "find ", "cat ", "sed -n ", "git diff")):
                    self.phase = "explore"
        elif failure:
            self.flag("control_failed")
        if d.get("stdout_truncated") or d.get("stderr_truncated") or d.get("truncated"):
            self.flag("tool_output_truncated")
        if d.get("scan_limit"):
            self.flag("repository_scan_limit")
        self.outcomes[call_id] = {"tool": name, "failed": bool(failure), "denied": bool(denied),
                                  "cancelled": bool(cancelled), "rejected": bool(rejected), "exit_code": code if type(code) is int else None,
                                  "round": self.rounds, "revision": self.revision, "stage_id": args.get("stage_id")}
        self.evaluate()
        self.checkpoint()
        if feedback:
            return self.routing_feedback(name, intent, routing_before)

    def routing_feedback(self, name, intent, before):
        """An observation-time receipt, not a separate routing decision."""
        after = self.routing_snapshot()
        weight = ROUTING_WEIGHTS.get(intent, 0)
        label = {"verification": "test/compile", "modification": "modify file",
                 "unknown": "unclassified"}.get(intent, intent or "not scored")
        fields = [f"{name}: {label} +{weight}"]
        expired = before["base"] + weight - after["base"]
        if expired:
            fields.append(f"window expiry -{expired}")
        bonus = after["bonus"] - before["bonus"]
        if bonus:
            source = after if bonus > 0 else before
            kind = "inspection streak" if source["inspection_streak_bonus"] and not source["mixed_bonus"] else "mixed"
            fields.append(f"{kind} bonus {bonus:+d}")
        remaining = max(0, after["threshold"] - after["score"])
        fields.append(f"score: {after['score']}/{after['threshold']}")
        fields.append(f"remaining routing budget: {remaining} points")
        if self.initialization_required():
            fields.append("begin_task required")
            if self.routing_penalty:
                fields.append("late initialization penalty active")
        return "; ".join(fields)

    def evaluate(self):
        t = self.thresholds
        for condition, flag in ((self.rounds >= t.rounds, "round_threshold"),
                                (self.calls >= t.calls, "tool_call_threshold"),
                                (len(self.observed_paths) >= t.distinct_paths, "path_threshold"),
                                (self.generated >= t.generated, "generated_token_threshold"),
                                (self.consecutive_failures >= t.failures, "consecutive_failures"),
                                (self.calls > 0 and self.rounds-self.last_progress_round >= t.no_progress, "stagnation"),
                                (self.calls > 0 and time.monotonic()-self.started >= t.elapsed, "elapsed_threshold")):
            if condition:
                self.flag(flag)
        if self.active_stage() and self.consecutive_failures >= t.planned_failure_warning:
            self.flag("planned_convergence_warning")
        else:
            self.active_flags.discard("planned_convergence_warning")
        # Generic latency/volume/failure signals remain available for diagnostics and
        # convergence, but are not evidence of an implementation task by themselves.
        routing = self.routing_snapshot()
        if routing["mixed_bonus"]:
            self.flag("mixed_execution_inspection")
        else:
            self.active_flags.discard("mixed_execution_inspection")
        if routing["inspection_streak_bonus"]:
            self.flag("inspection_streak_bonus")
        else:
            self.active_flags.discard("inspection_streak_bonus")
        if self.routing_enabled and self.mode == "lightweight" and not self.worker and routing["score"] >= t.routing_score:
            if self.routing_advised:
                self.routing_penalty = ("skip_explore" if self.successful_inspections >= t.routing_inspection_streak
                                        else "cap_explore")
                self.flag("late_task_initialization")
            self.mode, self.phase = "structured", "plan"
            self.flag("routing_score_threshold")
            self.flag("auto_escalated")
            self.events.append({"round": self.rounds, "signal": "weighted_routing", **self.routing_snapshot()})

    def routing_snapshot(self):
        recent_counts = Counter(name for name, _ in self.routing_recent)
        recent_intents = Counter(intent for _, intent in self.routing_recent)
        base = sum(ROUTING_WEIGHTS.get(intent, 0) * count for intent, count in recent_intents.items())
        lifetime_base = sum(ROUTING_WEIGHTS.get(intent, 0) * count for intent, count in self.routing_intent_counts.items())
        mixed = bool(recent_intents["inspection"] and recent_intents["modification"])
        mixed_bonus = self.thresholds.routing_mixed_bonus if mixed else 0
        streak = longest = 0
        for _, intent in self.routing_recent:
            streak = streak + 1 if intent == "inspection" else 0
            longest = max(longest, streak)
        streak_bonus = self.thresholds.routing_mixed_bonus if longest >= self.thresholds.routing_inspection_streak else 0
        # Alternative signals for the same complexity bonus, not additive.
        bonus = max(mixed_bonus, streak_bonus)
        return {"enabled": self.routing_enabled, "score": base + bonus, "base": base,
                "bonus": bonus, "mixed_bonus": mixed_bonus, "inspection_streak_bonus": streak_bonus,
                "longest_inspection_streak": longest, "advised": self.routing_advised,
                "advisory_threshold": self.thresholds.routing_advisory_score,
                "penalty": self.routing_penalty, "successful_inspections": self.successful_inspections,
                "lifetime_base": lifetime_base, "threshold": self.thresholds.routing_score,
                "tool_counts": dict(self.routing_counts), "recent_tool_counts": dict(recent_counts),
                "intent_counts": dict(self.routing_intent_counts), "recent_intent_counts": dict(recent_intents),
                "recent_window": self.thresholds.routing_window,
                "recent_tools": [name for name, _ in self.routing_recent]}

    def routing_advisory(self):
        """Issue once, only when the model actually has a chance to choose."""
        if (not self.routing_enabled or self.worker or self.mode != "lightweight"
                or self.task_declared or self.routing_advised
                or self.routing_snapshot()["score"] < self.thresholds.routing_advisory_score):
            return None
        self.routing_advised = True
        self.flag("routing_advised")
        self.checkpoint()
        return ("Backend routing advisory: complexity reached the advisory threshold. "
                "If substantial work remains, call begin_task now with remaining stages; "
                "if ready, answer normally. Continuing until mandatory escalation will "
                "restrict exploration: after five successful inspections, no standalone "
                "exploration stage and at most three remaining stages; otherwise exploration "
                "is capped at five calls. Keep implementation, verification and delivery where needed.")

    def penalty_notice(self):
        if self.routing_penalty == "skip_explore":
            return ("Late initialization penalty: substantial inspection already performed. "
                    "Use 2–3 remaining stages, no standalone explore stage. "
                    "Reuse existing evidence; bounded ancillary inspection remains available.")
        if self.routing_penalty == "cap_explore":
            return ("Late initialization penalty: any exploration stage is capped at five tool calls. "
                    "Reuse existing evidence; do not skip necessary verification.")
        return ""

    def simple_agent_probe(self):
        """Narrow, cheap recognition of explicit capability smoke tests, not a classifier."""
        prompt = self.objective.lower().strip()
        if len(prompt) > SMOKE_PROMPT_CHARS or not re.search(r"\b(?:subagents?|agents?|workers?|swarm|delegation)\b", prompt):
            return False
        if re.search(r"\b(?:implement|build|fix|refactor|patch|modify|rewrite|redesign|update|change|"
                     r"deliver|develop|structured task|task mode|begin_task|execution plan)\b", prompt):
            return False
        return bool(re.search(r"\b(?:smoke[ -]test|test (?:the )?(?:app|application|agents?|subagents?|workers?|swarm|delegation|capabilities)|"
                              r"(?:test|check|verify) (?:the )?capabilities|try (?:spawning|delegating|launching|starting))\b", prompt))

    def route_initial(self):
        """Only unmistakable large patch deliverables route before runtime evidence."""
        if not self.routing_enabled or self.worker or self.task_declared or self.mode == "structured":
            return
        prompt = self.objective.lower()
        # Questions and ordinary small patches should remain normal tool flows.
        if re.match(r"\s*(?:how (?:would|could|can|does|do|should)|what (?:is|are)|why|can you explain)\b", prompt):
            return
        actions = set(re.findall(r"\b(?:implement|patch|fix|refactor|customize|modify|update|add|change|redesign|build)\b", prompt))
        software = re.search(r"\b(?:backend|frontend|repository|code|module|tool|graph|app|tests|source|implementation)\b", prompt)
        artifact = re.search(r"\b(?:output|return|provide|generate|create|prepare|deliver)\b[^\n]{0,100}\bpatch\b", prompt)
        if software and artifact and len(prompt) >= IMPLEMENTATION_PROMPT_CHARS and len(actions) >= MIN_ACTION_SIGNALS:
            self.mode, self.phase = "structured", "plan"
            self.flag("initial_task_route")

    def initialization_required(self):
        return self.routing_enabled and not self.worker and self.mode == "structured" and not self.task_declared

    def initialization_tools(self):
        """A single portable schema, not an engine-specific forced-tool API."""
        import copy
        schema = copy.deepcopy(TASK_TOOLS[0])
        schema["function"]["description"] = (
            "Required task initialization. Reuse all work already done. "
            "Record only remaining steps and explicit success criteria; do not restart work."
        )
        schema["function"]["parameters"]["required"] = ["objective", "success_criteria"]
        if self.routing_penalty:
            schema["function"]["description"] += " " + self.penalty_notice()
        if self.routing_penalty == "skip_explore":
            steps = schema["function"]["parameters"]["properties"]["steps"]
            steps["maxItems"] = MAX_PENALIZED_STAGES
            phases = steps["items"]["properties"]["phase"]["enum"]
            phases.remove("explore")
        return [schema]

    def initialize_from_model(self, calls):
        """Accept only an exact standalone declaration containing meaningful planning."""
        if not self.initialization_required():
            raise ValueError("No pending task initialization")
        if len(calls) != 1 or (calls[0].get("function") or {}).get("name") != "begin_task":
            raise ValueError("Required standalone begin_task was not returned")
        args = json.loads(calls[0]["function"].get("arguments") or "{}")
        if not isinstance(args, dict) or not any(bounded_list(args.get("success_criteria", []))):
            raise ValueError("Task initialization requires nonempty steps and success criteria")
        result = self.control("begin_task", args)
        self.flag("task_initialized_by_gate")
        self.checkpoint()
        result["flags"] = sorted(self.active_flags)
        return result

    def initialize_backend(self, reason):
        """Bounded fallback: never let an ignored gate cause a second planning round."""
        if not self.initialization_required():
            raise ValueError("No pending task initialization")
        steps = [
                {"id": "inspect", "title": "Review only remaining requirements and evidence", "phase": "explore", "priority": 1},
                {"id": "implement", "title": "Carry out remaining authorized work", "phase": "implement", "priority": 0},
                {"id": "verify", "title": "Verify results and resolve defects", "phase": "verify", "priority": 2},
                {"id": "deliver", "title": "Deliver requested output", "phase": "finalize", "priority": 3}]
        if self.routing_penalty == "skip_explore":
            steps = steps[1:]
        result = self.control("begin_task", {
            "objective": self.objective.strip() or "Complete the current user request",
            "steps": steps,
            "success_criteria": ["Satisfy the latest user request; report any unverified or unfinished requirements"],
        })
        self.task_origin = "backend"
        self.flag("backend_task_initialized")
        self.events.append({"round": self.rounds, "signal": "initialization_fallback", "reason": reason})
        self.checkpoint()
        result["task_origin"] = self.task_origin
        result["flags"] = sorted(self.active_flags)
        return result

    @staticmethod
    def unique_call_ids(calls, previous_ids):
        """Some compatible engines reuse call_0 or omit IDs on subsequent requests."""
        used = set(previous_ids)
        for call in calls:
            if not call.get("id") or call["id"] in used:
                call["id"] = "call_" + uuid.uuid4().hex
            used.add(call["id"])
        return calls

    def _reset_convergence(self):
        """Health is local to a stage/node attempt; lifetime telemetry is not."""
        self.consecutive_failures = 0
        self.last_short_inspection = False
        self.last_diagnostic_result = False
        self.last_progress_round = self.rounds
        self.call_counts.clear()
        self.result_counts.clear()
        self.active_flags.difference_update({
            "tool_failed", "sandbox_exec_failed", "repo_inspect_failed", "tool_timeout",
            "consecutive_failures", "repeated_action", "repeated_observation", "stagnation",
            "convergence_stop", "planned_convergence_warning", "planned_convergence",
        })
        self.last_notice = None

    def _stalled(self):
        return (self.calls and self.rounds - self.last_progress_round >= self.thresholds.stop_no_progress
                and bool(self.active_flags & {"repeated_observation", "consecutive_failures"}))

    def should_stop(self):
        # The planned-task gate owns convergence, including recovery/validation.
        # Ordinary turns and workers retain their existing turn-wide stop.
        if self.active_stage() or (not self.worker and self.task_status != "inactive"):
            return False
        if not self.routing_enabled and not self.worker:
            return False
        if self._stalled():
            self.flag("convergence_stop")
            return True
        return False

    def decision(self, effort, cap=None, enabled=True, final=False, capabilities=None,
                 *, remaining_tokens=None):
        """Pin template-affecting effort once per logical turn; adapt only budget.
        The old positional cap is accepted for compatibility, but ignored.
        """
        if not self.effort_pinned:
            self.fixed_thinking = enabled and effort != "none"
            if capabilities is not None:
                self.effort_capabilities = capabilities.snapshot()
                if capabilities.levels is None:
                    self.flag("reasoning_capabilities_unknown")
            if not self.fixed_thinking:
                self.fixed_effort = ("none" if capabilities is None or
                                     "none" in (capabilities.levels or ()) else None)
            elif effort == "auto":
                self.fixed_effort = None
            elif capabilities is None:
                self.fixed_effort = effort if effort in (*EFFORTS, "minimal") else None
            else:
                self.fixed_effort = capabilities.ceiling(effort)
                if self.fixed_effort is None and capabilities.levels:
                    self.flag("no_supported_effort_under_ceiling")
            self.effective_effort_ceiling = self.fixed_effort
            self.effort_pinned = True

        if not self.fixed_thinking:
            policy = {"thinking_budget_tokens": 0}
        else:
            policy = {"thinking_budget_tokens": self._budget(final, remaining_tokens)}
        if self.fixed_effort is not None:
            policy["reasoning_effort"] = self.fixed_effort
        self.last_policy = policy
        return policy

    def _budget(self, final, remaining_tokens):
        objective = self.objective.strip()
        hard = re.search(r"\b(prove|derive|debug|diagnose|refactor|architect|optimiz\w*|"
                         r"implement|investigate|analy[sz]e|compare|trace|audit|design)\b", objective, re.I)
        failure = self.active_flags & {"consecutive_failures", "acceptance_failed",
                                      "stagnation", "repeated_observation", "inference_failed"}
        if self.rounds <= 1 and not self.calls and not self.worker and self.mode == "direct":
            phase = "initial"
        elif final or self.completion:
            phase = "finalize"
        elif failure:
            phase = "recover"
        else:
            phase = self.phase if self.phase in LEVELS else "plan"

        if phase == "initial":
            if re.fullmatch(r"(hi|hello|hey|thanks|thank you|ok|okay)[!. ]*", objective, re.I):
                budget = MIN_REASONING_TOKENS
            elif hard and re.search(r"\b(prove|derive)\b", objective, re.I):
                budget = MAX_REASONING_BUDGET
            elif hard or len(objective) > LONG_OBJECTIVE_CHARS:
                budget = INITIAL_HARD_TOKENS
            elif len(objective) <= ROUTINE_OBJECTIVE_CHARS and re.match(r"^(what (?:is|are)|define|what does)\b", objective, re.I):
                budget = INITIAL_QUESTION_TOKENS
            else:
                budget = INITIAL_DEFAULT_TOKENS
        else:
            budget = LEVELS[phase]
            if phase == "recover":
                # Retry with more room for real failures, not endless repetition.
                budget = MAX_REASONING_BUDGET if "acceptance_failed" in failure or self.consecutive_failures == 2 else RECOVERY_REASONING_BUDGET
                if self.active_flags & {"stagnation", "repeated_observation"}:
                    budget = STAGNATION_REASONING_TOKENS
            elif phase in {"implement", "diagnose", "plan"} and hard and len(objective) > LONG_OBJECTIVE_CHARS:
                budget += LONG_TASK_REASONING_BONUS
            elif phase == "finalize" and self.mode == "structured":
                budget = STRUCTURED_FINAL_REASONING_TOKENS

        # Only measured reasoning-token usage can tune the next comparable step.
        # No growth from elapsed time, long tool output, or unmeasured tokens.
        previous = (self.last_policy or {}).get("thinking_budget_tokens", 0)
        measured = self.last_reasoning_tokens
        if phase == self.last_budget_phase and previous > 0 and measured is not None and not failure:
            if measured >= REASONING_GROWTH_TRIGGER * previous and phase in {"plan", "implement", "diagnose"}:
                budget = min(int(budget * REASONING_GROWTH_MULTIPLIER), max(budget, previous + REASONING_GROWTH_INCREMENT))
            elif measured < REASONING_SHRINK_TRIGGER * previous and phase in {"routine", "explore", "verify"}:
                budget = max(MIN_REASONING_TOKENS, budget * 3 // 4)
        # A routine successful observation needs less thought than a fresh
        # exploration decision. Preserve heavy planning and failure budgets.
        if phase in {"routine", "explore"} and self.last_short_inspection and not failure:
            budget = min(budget, ROUTINE_RESULT_REASONING_TOKENS)
        stage = self.active_stage()
        if self.last_diagnostic_result and not stage and not self.worker and not failure and not final:
            budget = min(budget, DIAGNOSTIC_RESULT_REASONING_TOKENS)
        if stage and phase in {"explore", "implement", "diagnose", "plan", "verify", "recover"} and not final and not self.completion:
            node = self.active_dag_node()
            remaining = self.dag_node_available(node, stage) if self.dag is not None and node is not None else stage["budget"] - stage["calls"]
            if (1 <= remaining <= NEAR_LIMIT_REMAINING_CALLS and self.completion_window() is None
                    and not self.pending_recovery()
                    and not (self.active_flags & {"stagnation", "repeated_observation", "repeated_action"})):
                budget = int(budget * NEAR_LIMIT_MULTIPLIER)
        self.last_budget_phase = phase
        budget = max(MIN_REASONING_TOKENS, min(MAX_REASONING_BUDGET, budget))
        if type(remaining_tokens) is int and remaining_tokens > 0:
            # Reserve generation room for the answer/tool call; never flip
            # enable_thinking just because an enabled turn is short on space.
            budget = min(budget, max(1, remaining_tokens // 2))
        return budget

    def notice(self):
        actionable = sorted(self.active_flags & {"auto_escalated", "consecutive_failures", "stagnation",
                                                "repeated_observation", "tool_timeout", "user_update",
                                                "planned_convergence_warning"})
        if not actionable:
            self.last_notice = None
            return None
        signature = (tuple(actionable), self.revision)
        new_warning = ("planned_convergence_warning" in actionable and
                       (self.last_notice is None or "planned_convergence_warning" not in self.last_notice[0]))
        if signature == self.last_notice or (self.rounds-self.last_signal_round < NOTICE_MIN_ROUNDS and not new_warning):
            return None
        self.last_notice = signature
        self.last_signal_round = self.rounds
        text = "Backend signals (heuristic, not proof): " + ", ".join(actionable) + ". "
        if "auto_escalated" in actionable and not self.worker:
            text += f"Weighted routing score {self.routing_snapshot()['score']}/{self.thresholds.routing_score}; the backend requires initialization before further work. "
        if set(actionable) & {"consecutive_failures", "stagnation", "repeated_observation", "tool_timeout"}:
            text += "Avoid repeating unchanged failed actions. Inspect concrete error evidence, narrow scope or report a blocker. "
        if "planned_convergence_warning" in actionable:
            text += (f"Current attempt has {self.consecutive_failures} consecutive failures; "
                     f"at {self.thresholds.planned_failure_limit} the backend will require completion or partial reporting "
                     "(outside an active swarm). "
                     "Change approach now; do not repeat failing actions. ")
        if "user_update" in actionable:
            text += "Reassess plan and success criteria against the latest request."
        return text

    def resume_latest(self):
        """Explicit same-context continuation. Never replay actions or trust old verification."""
        if not self.context_id or self.journal is None or self.worker:
            raise ValueError("No persistent chat context is available")
        candidates = sorted(self.journal.parent.glob("*.json"), key=lambda p: p.name)
        def mtime(path):
            try:
                return path.stat().st_mtime
            except OSError:
                return 0
        candidates = sorted(candidates, key=mtime, reverse=True)[:200]
        for candidate in candidates:
            if candidate == self.journal or candidate.is_symlink():
                continue
            try:
                if candidate.stat().st_size > MAX_EVIDENCE_FILE_BYTES:
                    continue
                previous = json.loads(candidate.read_text(encoding="utf8"))
                if previous.get("context_id") != self.context_id or previous.get("mode") != "structured":
                    continue
                if previous.get("task_status") in {"completed", "partial", "cancelled"} or (previous.get("completion") or {}).get("status") == "completed":
                    raise RuntimeError("Latest task is terminal; start a new task")
                return previous
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        raise ValueError("No incomplete checkpoint found for this conversation")

    def emit_task_event(self, name, status, summary, *, source="backend"):
        """Optional UI/terminal observer; never changes execution or model history."""
        if self.event_sink is not None:
            try:
                self.event_sink(name, status, summary, source=source)
            except Exception:
                log.warning("Task telemetry delivery failed", exc_info=True)

    def active_stage(self):
        if self.task_status == "active" and self.stage_index < len(self.stages):
            return self.stages[self.stage_index]
        return None

    @staticmethod
    def public_stage(stage):
        return {k: v for k, v in stage.items() if k not in {"call_ids", "tool_counts"}} if stage else None

    def task_state(self):
        self._sync_dag_usage()
        state = {"task_id": self.logical_task_id, "task_status": self.task_status, "mode": self.mode,
                "task_origin": self.task_origin, "phase": self.phase, "stages": [self.public_stage(s) for s in self.stages],
                "active_stage": self.public_stage(self.active_stage()), "plan": self.plan, "criteria": self.criteria,
                "acceptance": self.acceptance, "completion": self.completion,
                "findings": self.findings, "resumed_from": self.resumed_from,
                "milestones": [{k: v for k, v in m.items() if k not in {"stage", "evidence_ids"}} for m in self.milestones[-3:]],
                "plan_update_allowed": self.plan_update_allowed, "routing_penalty": self.routing_penalty, "flags": sorted(self.active_flags)}
        if self.dag is not None:
            state["dag"] = self.dag.to_dict()
            state["dag_ready"] = [n.id for n in self.dag.ready(allow_partial=True)]
            pending = self.pending_recovery()
            if pending:
                state["dag_recovery"] = {"node_id": pending.id, "options": self.dag.recovery_options(pending.id)}
        window = self.completion_window()
        if window is not None:
            state["completion_validation"] = {"remaining_attempts": max(0, COMPLETION_VALIDATION_ATTEMPTS - window.get("completion_rejections", 0)),
                                              "reason": window.get("completion_validation_reason", "quota_exhausted"),
                                              "stage_id": self.active_stage()["id"],
                                              "node_id": self.active_dag_node().id if self.active_dag_node() else None}
        return state

    def completion_window(self):
        """Return validation state at quota exhaustion or a planned convergence gate."""
        stage = self.active_stage()
        if not stage:
            return None
        if self.dag is not None:
            node = self.active_dag_node()
            return node.result if node and (not self.dag_node_available(node, stage) or
                node.result.get("completion_validation_reason") == "convergence") else None
        return stage if (stage["calls"] >= stage["budget"] or
                         stage.get("completion_validation_reason") == "convergence") else None

    def _completion_receipts(self, stage, node=None):
        ids = list(node.result.get("call_ids", [])) if node else list(stage["call_ids"])
        if node:
            attempt = node.result.get("attempt_used", node.result.get("used_tools", 0))
            ids = ids[-attempt:] if attempt else []
        successful = [i for i in ids if i in self.outcomes and self._successful_receipt(self.outcomes[i])
                      and self.outcomes[i].get("stage_id") in (None, stage["id"])]
        return ids, successful

    @staticmethod
    def _successful_receipt(receipt):
        return (receipt.get("failed") is False
                and not any(receipt.get(k) for k in ("denied", "cancelled", "rejected"))
                and bool(receipt.get("tool")) and receipt.get("tool") not in CONTROL_NAMES
                and receipt.get("exit_code") in (None, 0))

    def resolve_completion_evidence(self, ids):
        if ids != [LATEST_EVIDENCE_ALIAS]:
            return ids
        stage = self.active_stage()
        if not stage:
            raise TaskArgumentError("No active stage for evidence alias")
        own, successful = self._completion_receipts(stage, self.active_dag_node())
        if not own or own[-1] not in successful:
            raise ValueError("Latest admitted execution is not successful; cannot resolve evidence alias")
        return [own[-1]]

    def _validate_completion(self, stage, node, ids):
        own, successful = self._completion_receipts(stage, node)
        used = node.result.get("attempt_used", node.result.get("used_tools", 0)) if node else stage["calls"]
        if not set(ids) <= set(successful):
            raise TaskArgumentError("Cite successful current-attempt tool evidence; eligible IDs: " + canonical(successful))
        if node and node.retries and not used:
            raise ValueError("A retry needs current-attempt execution evidence; report partial or perform recovery work")
        if used and (len(own) != used or (node and len(node.result.get("call_ids", [])) != node.result.get("used_tools", 0))):
            raise ValueError("Admitted call records are incomplete; cannot verify completion")
        if used and (not own or own[-1] not in successful):
            raise ValueError("Latest admitted execution has no successful receipt; report partial or repair before marking done")
        if used and not ids:
            raise TaskArgumentError("Cite successful current-attempt tool evidence; eligible IDs: " + canonical(successful))
        # Tool receipts attest execution, not semantic correctness of arbitrary
        # model claims. No-tool stages have no execution evidence to verify.
        return {"status": "receipts_verified" if ids else "no_execution_evidence",
                "evidence_ids": list(ids), "semantic_verified": False}

    def prompt_tools(self, tools):
        """Stable main-turn catalog, independent of task state and stage ID.

        Permission/routing-mode filtering happens separately; task_tools is
        the per-round dispatcher admission policy, not the prompt catalog.
        """
        if not self.routing_enabled and not self.worker:
            return [t for t in tools if t["function"]["name"] not in CONTROL_NAMES]
        return stable_task_tools(
            [t for t in tools if t["function"]["name"] != "complete_task"], CONTROL_NAMES)

    def pending_recovery(self):
        stage = self.active_stage()
        if self.dag is None or not stage:
            return None
        return next((n for n in self.dag.nodes if n.stage == stage["id"] and
                     n.status in {"partial", "failed", "blocked"} and
                     n.result.get("decision") in {"recover", "decompose", "hold"}), None)

    def task_tools(self, tools):
        if not self.routing_enabled and not self.worker:
            return [t for t in tools if t["function"]["name"] not in CONTROL_NAMES]
        stage = self.active_stage()
        if not stage:
            allowed = {"begin_task", "resume_task"}
            if self.simple_agent_probe() and not self.initialization_required() and not self.routing_advised:
                allowed.discard("begin_task")
            return [t for t in tools if t["function"]["name"] not in CONTROL_NAMES - allowed]
        tools = [t for t in tools if t["function"]["name"] not in
                 {"begin_task", "resume_task", "complete_task"} and
                 (t["function"]["name"] != "update_task" or self.plan_update_allowed)]
        pending = self.pending_recovery()
        if pending:
            options = self.dag.recovery_options(pending.id)
            allowed = {"stop_task", "cancel_task"}
            if "retry" in options:
                allowed.add("retry_node")
            if "decompose" in options:
                allowed.add("decompose_node")
            return [t for t in tools if t["function"]["name"] in allowed]
        tools = [t for t in tools if t["function"]["name"] not in {"retry_node", "decompose_node"}]
        if self.completion_window() is not None:
            return [t for t in tools if t["function"]["name"] in {"marked_current_stage_done", "marked_current_stage_partial", "stop_task", "cancel_task"}]
        return staged_tools(tools, stage["id"], CONTROL_NAMES)

    @staticmethod
    def stage_tool_counts(stage, outcomes):
        """Upgrade earlier staged journals without inventing missing call names."""
        if "tool_counts" not in stage:
            counts = Counter(outcomes.get(i, {}).get("tool") or "unknown"
                             for i in stage.get("call_ids", []))
            missing = stage.get("calls", 0) + stage.get("retry_calls", 0) - sum(counts.values())
            if missing > 0:
                counts["unknown"] += missing
            stage["tool_counts"] = dict(counts)
        return Counter(stage["tool_counts"])

    def dag_action(self, action, node_id=None, *, count=1, status="completed", result=None,
                   allow_partial=False, refactor=False, children=None):
        """Backend-owned DAG operations with terminal/thinking notifications."""
        if self.dag is None:
            raise ValueError("No DAG is active for this task")
        if action == "ready":
            return [n.to_dict() for n in self.dag.ready(allow_partial=allow_partial)]
        if action == "start":
            node = self.dag.start(node_id, allow_partial=allow_partial)
            self._reset_convergence()
            self._dag_event("node_started", "running", node,
                            f"Node {node.id} started in stage {node.stage}; budget {node.tool_budget} calls")
            self.checkpoint()
            return {"action": "start", "node": node.to_dict(), "ready": [n.id for n in self.dag.ready()]}
        if action == "charge":
            remaining = self.dag.charge(node_id, count)
            self._sync_dag_usage()
            self.checkpoint()
            return {"action": "charge", "node_id": node_id, "remaining": remaining,
                    "global_remaining": self.dag.remaining()}
        if action == "finish":
            node = self.dag.finish(node_id, status, result)
            self._dag_event("node_finished", status, node,
                            f"Node {node.id} finished with status {status}; "
                            f"{node.result.get('used_tools', 0)} calls used")
            self.checkpoint()
            return {"action": "finish", "node": node.to_dict(), "ready": [n.id for n in self.dag.ready()]}
        if action == "recover":
            outcome = self.dag.recover_partial(node_id, children=children)
            decision = outcome["decision"]
            node = self.dag.node(node_id)
            self._dag_event("node_recovery", decision, node,
                            f"Node {node.id} partial result: {decision}; importance {node.importance}; "
                            f"retry budget {node.tool_budget}")
            self.checkpoint()
            return {"action": "recover", **outcome}
        if action == "retry":
            node = self.dag.retry(node_id, refactor=refactor)
            self._dag_event("node_retry", "pending", node,
                            f"Node {node.id} retry {node.retries}; checkpoint resumed with {node.tool_budget} calls")
            self.checkpoint()
            return {"action": "retry", "node": node.to_dict(), "ready": [n.id for n in self.dag.ready()]}
        if action == "decompose":
            new_nodes = self.dag.decompose(node_id, children or [])
            parent = self.dag.node(node_id)
            self._dag_event("node_decomposed", "decomposed", parent,
                            f"Node {parent.id} decomposed into {len(new_nodes)} nodes; special stage "
                            f"{DECOMPOSITION_STAGE} has {DECOMPOSITION_TOOL_BUDGET} calls and at most 3 nodes")
            self._sync_dag_stages()
            self.checkpoint()
            return {"action": "decompose", "children": [n.to_dict() for n in new_nodes],
                    "ready": [n.id for n in self.dag.ready()]}
        raise ValueError(f"Unknown DAG action: {action}")

    def _dag_event(self, name, status, node, summary, *, source="backend"):
        """Send one concise thinking update and a complete terminal log line."""
        self.emit_task_event(name, status, summary, source=source)
        if name in {"node_finished", "node_recovery", "node_decomposed"}:
            self.milestone(summary, automatic=True, persist=False)

    def active_dag_node(self):
        stage = self.active_stage()
        if self.dag is None or not stage:
            return None
        return next((n for n in self.dag.nodes if n.stage == stage["id"] and n.status == "running"), None)

    def _sync_dag_usage(self):
        """Project the DAG ledger into controller stages; never increment a second ledger."""
        if self.dag is None:
            return
        for stage in self.stages:
            stage["calls"], stage["retry_calls"] = self.dag.stage_usage(stage["id"])

    def dag_node_available(self, node, stage):
        available = self.dag.available(node.id)
        if not self.dag.uses_retry_pool(node):
            used, _ = self.dag.stage_usage(stage["id"])
            available = min(available, max(0, stage["budget"] - used))
        return available

    def schedule_dag(self):
        self._sync_dag_usage()
        stage = self.active_stage()
        if self.dag is None or not stage:
            return None
        if self.active_dag_node() or self.pending_recovery():
            return None
        ready = [n for n in self.dag.ready(allow_partial=True) if n.stage == stage["id"]]
        stage_remaining = stage["budget"] - stage["calls"]
        if ready and self.dag_node_available(ready[0], stage):
            node = ready[0]
            # Initial attempts use their stage envelope; retries use the
            # independent task-wide reserve, even at the ordinary stage cap.
            self.dag.start(node.id, allow_partial=True)
            self._reset_convergence()
            self._dag_event("node_started", "running", node,
                            f"Node {node.id} started in stage {stage['id']}; "
                            f"{stage_remaining} ordinary stage calls, {self.dag.retry_remaining()} retry calls "
                            f"and {self.dag.remaining()} aggregate calls remain")
            self.checkpoint()
            return None
        if ready:
            node = ready[0]
            self.dag.start(node.id, allow_partial=True)
            self.dag.finish(node.id, "partial", node.result)
            outcome = self.dag.recover_partial(node.id)
            if outcome["decision"] == "recover":
                self.checkpoint()
                return None
            if outcome["decision"] not in {"advance", "retry"}:
                self.close_task("paused", f"Node {node.id} has no remaining execution budget")
                return self.task_state()
            self.checkpoint()
            return self.schedule_dag()
        nodes = [n for n in self.dag.nodes if n.stage == stage["id"]]
        unresolved = [n for n in nodes if n.status in {"pending", "running", "partial", "failed", "blocked"}
                      and n.importance != "low"]
        if unresolved:
            self.close_task("paused", "DAG dependencies or mandatory recovery unresolved: " + ", ".join(n.id for n in unresolved))
            return self.task_state()
        for node in nodes:
            if node.status == "pending":
                node.status = "blocked"
        done = all(n.status in {"completed", "decomposed"} for n in nodes)
        status = "done" if done else "forced_partial"
        summary = ("DAG stage resolved" if done else
                   "DAG dependencies, node budget, or global budget blocked remaining work")
        return self.advance_stage(status, summary, source="backend")

    def charge_stage_calls(self, calls, available_names):
        """Atomic admission of a batch. Failed executions consume budget."""
        self._sync_dag_usage()
        stage = self.active_stage()
        if not stage:
            return
        if self.completion_window() is not None or self.pending_recovery():
            raise ValueError("Completion validation or mandatory recovery: no execution calls permitted")
        reads = 0
        node = self.active_dag_node() if self.dag is not None else None
        if self.dag is not None and node is None:
            raise ValueError("No active DAG node")
        retry = node is not None and self.dag.uses_retry_pool(node)
        if not retry and stage["calls"] + len(calls) > stage["budget"]:
            raise ValueError("Batch exceeds remaining stage budget; split it")
        for call in calls:
            fn = call.get("function") or {}
            args = json.loads(fn.get("arguments") or "{}")
            if fn.get("name") not in available_names or not isinstance(args, dict):
                raise TaskArgumentError("Tool is unavailable or arguments are invalid")
            if args.get("stage_id") != stage["id"] or not isinstance(args.get("summary"), str) or not args["summary"].strip() or len(args["summary"]) > MAX_STAGE_SUMMARY_CHARS:
                raise TaskArgumentError(f"Every call requires stage_id={stage['id']!r} and nonempty summary; correct metadata and resend the batch")
            reads += int(inspection_call(fn["name"], args))
        prior_reads = node.result.get("attempt_reads", 0) if retry else stage["reads"]
        if stage["phase"] != "explore" and prior_reads + reads > MAX_ANCILLARY_READS:
            self.flag("stage_inspection_limit")
            raise ValueError("Ancillary inspection limit (3) reached; advance actual stage work")
        ids = [call["id"] for call in calls]
        if len(set(ids)) != len(ids) or set(ids) & set(stage["call_ids"]):
            raise ValueError("Duplicate stage call IDs")
        if self.dag is not None:
            self.dag.charge(node.id, len(calls))
            node.result.setdefault("call_ids", []).extend(ids)
        counts = self.stage_tool_counts(stage, self.outcomes)
        counts.update(call["function"]["name"] for call in calls)
        stage["tool_counts"] = dict(counts)
        if retry:
            stage["retry_reads"] = stage.get("retry_reads", 0) + reads
            node.result["attempt_reads"] = prior_reads + reads
        else:
            stage["reads"] += reads
        if self.dag is None:
            stage["calls"] += len(calls)
        else:
            self._sync_dag_usage()
        stage["call_ids"].extend(ids)
        stage["argument_rejections"] = 0
        if node is not None:
            pool = "retry" if retry else ("decomposition" if node.stage == DECOMPOSITION_STAGE else "ordinary")
            self._dag_event("node_tools", "charged", node,
                            f"Node {node.id}: {len(calls)} calls charged to {pool} pool; "
                            f"stage usage {stage['calls']}/{stage['budget']}, stage retries {stage['retry_calls']}; "
                            f"node remaining {self.dag.available(node.id)}, "
                            f"retry reserve remaining {self.dag.retry_remaining()}, "
                            f"aggregate remaining {self.dag.remaining()}")
        self.checkpoint()

    def stage_notice(self):
        self._sync_dag_usage()
        stage = self.active_stage()
        if not stage:
            return None
        remaining = stage["budget"] - stage["calls"]
        pending = self.pending_recovery()
        if pending:
            options = self.dag.recovery_options(pending.id)
            return ("Backend requires recovery of this unfinished node: " + canonical(pending.to_dict()) +
                    ". Choose an available recovery action: " + canonical(options) +
                    ". retry_node({node_id}) retries the same node; decompose_node({node_id, children}) "
                    "splits it into 2–3 children using the one-time decomposition reserve. "
                    "Prefer a retry for localized fixes; decompose when the node is too broad or retries are exhausted. "
                    "Ordinary tools and advancement are disabled until recovery succeeds; pause if neither option is viable.")
        node = self.active_dag_node()
        window = self.completion_window()
        if window is not None:
            own, successful = self._completion_receipts(stage, node)
            reason = ("stagnation detected; remaining attempt allowance is closed"
                      if window.get("completion_validation_reason") == "convergence" else "quota exhausted")
            return (f"Backend completion validation: stage {stage['id']}" +
                    (f", node {node.id}" if node else "") +
                    f"; {reason}, {max(0, COMPLETION_VALIDATION_ATTEMPTS - window.get('completion_rejections', 0))} submission attempts remain. "
                    "No ordinary tools are permitted. Submit marked_current_stage_done with successful evidence IDs, "
                    "or marked_current_stage_partial if unfinished (DAG recovery will then expose retry/decomposition choices). "
                    f"Eligible evidence IDs: {canonical(successful)}. Latest admitted receipt: "
                    f"{own[-1] if own else 'none'}; successful: {bool(own and own[-1] in successful)}. "
                    "Use stop_task to pause. Do not claim unverified accomplishments.")
        retry = node is not None and self.dag.uses_retry_pool(node)
        usable = self.dag_node_available(node, stage) if node else None
        warning = usable if retry else remaining
        threshold = min(5, (node.tool_budget if retry else stage["budget"]) - 1)
        own, successful = self._completion_receipts(stage, node)
        evidence_notice = (f" Recent successful admitted receipts: {canonical(successful[-RECENT_EVIDENCE_IDS:])}. "
                           f"Latest admitted receipt successful: {bool(own and own[-1] in successful)}. "
                           'Use evidence_ids=["latest_successful"] or exact IDs; never invent a receipt.')
        signature = (stage["id"], node.id if node else None, usable,
                     warning if warning <= threshold else None, stage["rejections"],
                     self.dag.retry_remaining() if node else None, len(own), tuple(successful[-RECENT_EVIDENCE_IDS:]),
                     stage.get("argument_rejections", 0))
        if signature == self.stage_notice_signature:
            return None
        self.stage_notice_signature = signature
        stage_pool = "decomposition" if stage["id"] == DECOMPOSITION_STAGE else "ordinary"
        if signature[3] is not None:
            self.flag("stage_budget_warning")
            detail = (f"Node {node.id}: {usable} retry calls usable; shared reserve "
                      f"{self.dag.retry_remaining()}/{self.dag.retry_budget} remaining; "
                      f"{stage_pool} stage quota unchanged ({remaining} remaining)"
                      if retry else f"Stage {stage['id']}: {remaining} {stage_pool} calls remaining ({stage['calls']}/{stage['budget']} used)")
            self.emit_task_event("stage_budget", "warning", detail)
        if node:
            return ("Backend active DAG node: " + canonical(node.to_dict()) +
                    f". Stage {stage['id']}; {remaining} {stage_pool} stage calls remain; "
                    f"{self.dag_node_available(node, stage)} usable node calls remain "
                    f"(pool: {'retry' if retry else stage_pool}). "
                    f"Shared retry reserve: {self.dag.retry_remaining()}/{self.dag.retry_budget} remaining; "
                    f"aggregate: {self.dag.remaining()}/{self.dag.global_tool_budget} remaining. "
                    "Execute only this node. Call marked_current_stage_done with node_id, evidence_ids and satisfied_requirements to complete it. "
                    "At zero remaining calls submit completion evidence or mark partial; ordinary calls are disabled." + evidence_notice)
        return ("Backend execution stage: " + canonical(self.public_stage(stage)) +
                f". {remaining} ordinary calls remain. Every ordinary call requires this stage's ID and a summary. "
                "At the exact cap, report completion or partial in the bounded validation window. "
                "Five rejected/non-progressing execution rounds can force advancement. "
                "Later stages may perform at most 3 ancillary inspection calls each; no backwards transitions." + evidence_notice)

    def milestone(self, summary, next_action="", ids=(), *, automatic=False, persist=True):
        stage = self.active_stage()
        entry = {"id": uuid.uuid4().hex, "stage_id": stage["id"] if stage else None,
                 "summary": summary, "next_action": next_action, "evidence_ids": list(ids),
                 "automatic": automatic, "round": self.rounds,
                 "stage": dict(stage) if stage else None}
        self.milestones = (self.milestones + [entry])[-64:]
        if persist:
            self.checkpoint()
        if automatic:
            self.emit_task_event("task_checkpoint", "recorded",
                                 f"Stage {entry['stage_id'] or 'none'}: {summary}. Next: {next_action or 'preserve current state'}")
        return entry

    def _sync_dag_stages(self):
        """Keep controller stages aligned with backend-owned DAG stages."""
        if self.dag is None:
            return
        by_id = {stage["id"]: stage for stage in self.stages}
        for spec in self.dag.stage_specs:
            ident = spec.get("id")
            if not ident or ident in by_id:
                continue
            phase = spec.get("phase", "implement")
            priority = spec.get("priority", 0)
            budget = spec.get("budget", DECOMPOSITION_TOOL_BUDGET)
            stage = {"id": ident, "title": spec.get("title", ident), "phase": phase,
                     "priority": priority, "budget": budget, "calls": 0, "reads": 0,
                     "rejections": 0, "call_ids": [], "tool_counts": {},
                     "status": "pending", "note": ""}
            parent = by_id.get(spec.get("parent_stage"))
            index = self.stages.index(parent) if parent is not None else len(self.stages)
            active_parent = parent is not None and parent is self.active_stage()
            self.stages.insert(index, stage)
            by_id[ident] = stage
            if active_parent:
                parent["status"] = "pending"
                parent["rejections"] = 0
                stage["status"] = "active"
                self.stage_index = index
                self.phase, self.current_step = stage["phase"], ident
                self.stage_notice_signature = None
                self.emit_task_event("stage_advance", "recovery",
                                     f"Stage {parent['id']} suspended for decomposition; "
                                     f"{parent['calls']}/{parent['budget']} original calls preserved",
                                     source="backend")
        # Recovery runs before the suspended parent resumes with its original counters.
        self._sync_dag_usage()

    def advance_stage(self, status, summary, ids=(), *, source=None):
        self._sync_dag_usage()
        stage = self.active_stage()
        if not stage:
            raise ValueError("No active stage")
        if self.dag is not None:
            nodes = [n for n in self.dag.nodes if n.stage == stage["id"]]
            if any(n.importance != "low" and n.status not in {"completed", "decomposed"} for n in nodes):
                raise ValueError("Mandatory DAG recovery prevents stage advancement")
            if status == "done" and any(n.status not in {"completed", "decomposed", "partial"} for n in nodes):
                raise ValueError("Unresolved DAG nodes prevent stage completion")
            if status != "done":
                for node in nodes:
                    if node.status == "running":
                        self.dag.finish(node.id, "partial", node.result)
                        self._dag_event("node_forced_advance", "partial", node,
                                        f"Node {node.id} forced to partial when stage {stage['id']} advanced")
                    elif node.status == "pending":
                        node.status = "blocked"
                        self._dag_event("node_forced_advance", "blocked", node,
                                        f"Node {node.id} blocked when stage {stage['id']} advanced")
        stage.update(status=status, note=summary)
        if not self.worker and self.context_id:
            from adaptive_routing.task_cache import task_cache, safely
            safely(task_cache.record_stage, self.context_id, self.logical_task_id, stage["id"], stage["phase"], status, summary, ids)
        evidence = list(dict.fromkeys([*ids, *(i for i in stage["call_ids"] if i in self.outcomes)]))
        if self.dag is not None:
            self._sync_dag_stages()
        next_action = self.stages[self.stage_index + 1]["title"] if self.stage_index + 1 < len(self.stages) else "Final reporting"
        self.milestone(summary, next_action, ids=evidence, automatic=True, persist=False)
        if status == "done":
            self.completed_steps.append(stage["id"])
        else:
            self.flag("stage_forced_partial")
        self.stage_index += 1
        self._reset_convergence()
        self.active_flags.difference_update({"stage_budget_warning", "stage_inspection_limit"})
        if self.dag is not None:
            self._sync_dag_stages()
        if self.stage_index == len(self.stages):
            all_done = all(s["status"] == "done" for s in self.stages)
            self.close_task("checking" if self.acceptance or self.defer_final_acceptance else "completed" if all_done else "partial",
                            "Final stage reached")
        else:
            self.stages[self.stage_index]["status"] = "active"
            self.phase = self.stages[self.stage_index]["phase"]
            self.current_step = self.stages[self.stage_index]["id"]
        if self.dag is not None:
            self._sync_dag_stages()
        self.checkpoint()
        next_stage = self.active_stage()
        destination = (f"{next_stage['id']} ({next_stage['budget']} calls)" if next_stage else self.task_status)
        counts = self.stage_tool_counts(stage, self.outcomes)
        invoked = ", ".join(f"{name} × {count}" for name, count in counts.items()) or "none"
        usage = f"{stage['calls']}/{stage['budget']} calls"
        if self.dag is not None:
            usage += f" (ordinary), {stage.get('retry_calls', 0)} retry calls"
        self.emit_task_event("stage_advance", status,
                             f"Stage {stage['id']} ({usage}) -> {destination}. "
                             f"Tools (admitted): {invoked}. {summary[:200]}",
                             source=source or ("model" if status == "done" else "backend"))
        return self.task_state()

    def reject_stage_attempt(self, reason="Non-progressing or rejected action", *, argument_error=False):
        stage = self.active_stage()
        if stage:
            window = self.completion_window()
            if window is not None:
                window["completion_rejections"] = window.get("completion_rejections", 0) + 1
                count = window["completion_rejections"]
                label = f"completion validation {count}/{COMPLETION_VALIDATION_ATTEMPTS}"
            elif argument_error:
                stage["argument_rejections"] = stage.get("argument_rejections", 0) + 1
                label = f"argument correction {stage['argument_rejections']}/{MAX_ARGUMENT_REJECTIONS}"
            else:
                stage["rejections"] += 1
                label = f"{stage['rejections']}/5 rejected rounds"
            self.flag("stage_gate_rejected")
            self.checkpoint()
            self.emit_task_event("stage_gate", "rejected", f"Stage {stage['id']} ({label}): {reason}")

    def _recover_node(self, node, summary, *, source="backend"):
        stage = self.active_stage()
        self.dag.finish(node.id, "partial", {**node.result, "summary": summary})
        stage["rejections"] = 0
        stage["argument_rejections"] = 0
        outcome = self.dag.recover_partial(node.id)
        self._dag_event("node_recovery", outcome["decision"], node,
                        f"Node {node.id} partial recovery: {outcome['decision']}; "
                        f"importance {node.importance}; reason {summary}", source=source)
        self.milestone(f"Node {node.id}: {outcome['decision']} after partial result",
                       automatic=True, persist=False)
        if outcome["decision"] == "hold":
            self.close_task("paused", f"Node {node.id} requires recovery but retry/decomposition budget is exhausted")
            return self.task_state()
        if outcome["decision"] == "recover":
            self.checkpoint()
            return self.task_state()
        transition = self.schedule_dag()
        while transition and self.active_stage() and not self.active_dag_node() and not self.pending_recovery():
            transition = self.schedule_dag()
        return self.task_state()

    def enforce_stage_limit(self, *, allow_convergence=True):
        stage = self.active_stage()
        if not stage:
            return None
        if stage.get("argument_rejections", 0) >= MAX_ARGUMENT_REJECTIONS:
            self.close_task("paused", "Repeated argument errors; correct the tool metadata and resume this stage")
            return self.task_state()
        pending = self.pending_recovery()
        if pending:
            if stage["rejections"] >= MAX_RECOVERY_REJECTIONS or not self.dag.recovery_options(pending.id):
                self.close_task("paused", f"Required DAG recovery unavailable or rejected for {pending.id}")
                return self.task_state()
            return None
        node = self.active_dag_node()
        window = self.completion_window()
        if window is not None:
            if not window.get("completion_validation_open"):
                window["completion_validation_open"] = True
                self.emit_task_event("completion_validation", "waiting",
                                     f"Stage {stage['id']}: tool allowance exhausted; completion evidence or partial report required")
                self.checkpoint()
            if window.get("completion_rejections", 0) < COMPLETION_VALIDATION_ATTEMPTS:
                return None
            reason = "Completion validation exhausted; completion not established"
            if node:
                return self._recover_node(node, reason)
            return self.advance_stage("forced_partial", reason, source="backend")
        if stage["rejections"] >= MAX_RECOVERY_REJECTIONS:
            reason = "Five rejected/non-progressing execution rounds; completion not established"
            if node:
                return self._recover_node(node, reason)
            if self.dag is None:
                return self.advance_stage("forced_partial", reason, source="backend")
        # Check exhaustion/rejection gates first. A last admitted successful
        # operation must still get its normal evidence-validation opportunity.
        if (allow_convergence and self.routing_enabled and (node or self.dag is None)
                and (self.consecutive_failures >= self.thresholds.planned_failure_limit or self._stalled())):
            target = node.result if node else stage
            target["completion_validation_reason"] = "convergence"
            target["completion_validation_open"] = True
            self.flag("planned_convergence")
            detail = f"Stage {stage['id']}" + (f", node {node.id}" if node else "")
            self.milestone(f"{detail}: convergence detected; attempt closed for completion validation",
                           "Submit completion evidence or report partial", automatic=True, persist=False)
            self.emit_task_event("planned_convergence", "waiting",
                                 f"{detail}: stopped ordinary calls; resolve completion or partial before recovery")
            self.checkpoint()
            return self.task_state()
        if self.dag is not None:
            transition = self.schedule_dag()
            while transition and self.active_stage() and not self.active_dag_node():
                next_transition = self.schedule_dag()
                if not next_transition:
                    break
                transition = next_transition
            return self.task_state() if transition else None
        return None

    def close_task(self, status, reason, *, details=None):
        self.task_status = status
        self.completion = {"status": status, "summary": reason, "criteria_verified": False, **(details or {})}
        self.phase = "finalize"
        self.checkpoint()
        self.emit_task_event("task_status", status, reason)
        if status != "checking" and not self.worker and self.context_id:
            from adaptive_routing.task_cache import task_cache, safely
            safely(task_cache.finish, self.context_id, self.logical_task_id, status, reason)
        # Measure the actual logical task latency independently of individual tools.
        if status != "checking" and not self.worker:
            from resources.resource_monitor import resource_monitor
            resource_monitor.report("task.elapsed_s", time.monotonic()-self.started,
                                    outcome="ok" if status == "completed" else status)

    def control(self, name, args, *, cancellation_approved=False):
        if not self.routing_enabled or self.worker or not isinstance(args, dict) or name not in CONTROL_NAMES:
            raise ValueError("Invalid main task control")
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in TASK_TOOLS}
        schema = schemas[name]
        missing = set(schema["required"]) - set(args)
        # Legacy no-tool completions have no receipt to cite. Used attempts
        # still require explicit evidence (or the explicit alias).
        if name == "marked_current_stage_done" and missing == {"evidence_ids"} and self.active_stage():
            own, _ = self._completion_receipts(self.active_stage(), self.active_dag_node())
            if not own:
                missing.clear()
        unknown = set(args) - set(schema["properties"])
        if missing or unknown:
            raise TaskArgumentError(f"{name}: missing arguments {sorted(missing)}; unknown arguments {sorted(unknown)}; "
                             f"allowed arguments {sorted(schema['properties'])}")
        if name == "begin_task":
            if self.simple_agent_probe() and not self.initialization_required() and not self.routing_advised:
                raise ValueError("Routine agent capability probe: use normal tools without task initialization")
            if self.task_declared:
                raise ValueError("Task already started; no budget reset")
            objective = bounded_text(args["objective"], 16000)
            criteria = bounded_list(args["success_criteria"])
            if not objective or not any(criteria):
                raise ValueError("Objective and success criteria required")
            has_steps = "steps" in args and args["steps"] is not None
            has_dag = "dag" in args and args["dag"] is not None
            if has_steps == has_dag:
                raise ValueError("Provide either steps or a DAG: exactly one planning representation is required")
            if has_dag:
                raw_dag = args["dag"]
                try:
                    # DAG stage declarations are made first.  The backend uses
                    # their priorities/phase caps to create the stage envelopes,
                    # then validates and allocates nodes against those envelopes.
                    declared = raw_dag.get("stages") if isinstance(raw_dag, dict) else None
                    if declared is not None:
                        # Reserve the special decomposition envelope up front.
                        dag_stage_max = DAG_NORMAL_TOOL_BUDGET
                        stages = make_stages(declared, minimum=2, maximum=dag_stage_max)
                        self.dag = build_dag(raw_dag, stage_budgets={s["id"]: s["budget"] for s in stages},
                                             stage_specs=stages, stage_order=[s["id"] for s in stages])
                        self.dag.stage_order = [s["id"] for s in stages]
                    else:
                        # Backward-compatible backend restore/legacy calls still
                        # work, although the public schema now requires stages.
                        self.dag = build_dag(raw_dag)
                        stages = make_stages(stages_for_task(),
                                             maximum=DAG_NORMAL_TOOL_BUDGET)
                        self.dag.stage_budgets = {s["id"]: s["budget"] for s in stages
                                                  if s["id"] in self.dag.stage_budgets}
                        self.dag.stage_order = [s["id"] for s in stages if s["id"] in self.dag._stages()]
                except (ValueError, TypeError) as exc:
                    self.dag = None
                    raise ValueError(f"Invalid DAG: {exc}")
                if self.routing_penalty == "skip_explore":
                    if any(n.stage == "exploration" for n in self.dag.nodes):
                        self.dag = None
                        raise ValueError(self.penalty_notice())
                    stages = [s for s in stages if s["id"] != "exploration"]
                    self.dag.stage_order = [s["id"] for s in stages]
            else:
                self.dag = None
                stages = make_stages(args["steps"], maximum=GLOBAL_TOOL_BUDGET)
            if self.routing_penalty == "skip_explore":
                if len(stages) > MAX_PENALIZED_STAGES or any(s["phase"] == "explore" for s in stages):
                    raise ValueError(self.penalty_notice())
            elif self.routing_penalty == "cap_explore":
                for stage in stages:
                    if stage["phase"] == "explore":
                        stage["budget"] = min(stage["budget"], 5)
            checks = with_deliverables(args.get("acceptance", []), args.get("deliverables", []))
            self.objective, self.criteria, self.stages, self.acceptance = objective, criteria, stages, list(checks)
            self.stage_index = 0
            self.stages[0]["status"] = "active"
            self.plan = [s["title"] for s in stages]
            self.mode, self.task_status, self.task_origin, self.task_declared = "structured", "active", "model", True
            self.phase, self.current_step = stages[0]["phase"], stages[0]["id"]
            self.completion, self.verified = None, False
            self._reset_convergence()
            if self.dag is not None:
                self.dag.set_stage_specs(stages)
                self._sync_dag_usage()
                edges = self.dag.to_dict()["edges"]
                self.emit_task_event("dag_topology", "accepted",
                                     f"DAG accepted: {len(self.dag.nodes)} nodes, {len(edges)} explicit edges: "
                                     + canonical(edges), source="backend")
                if len(self.dag.nodes) > 1 and not edges:
                    self.flag("dag_no_explicit_edges")
                    self.emit_task_event("dag_topology", "warning",
                                         "No explicit predecessor edges supplied; only stage barriers apply.",
                                         source="backend")
        elif name == "resume_task":
            if self.task_declared:
                raise ValueError("Current turn already initialized a task")
            previous = self.resume_latest()
            if not previous.get("stages") or previous.get("task_status") not in {"paused", "active", "checking"}:
                raise ValueError("No resumable staged task")
            self.resumed_from = previous["id"]
            self.logical_task_id = previous.get("logical_task_id", previous["id"])
            self.stages, self.stage_index = previous["stages"], previous["stage_index"]
            admitted = {i for stage in self.stages for i in stage["call_ids"]}
            self.outcomes.update({i: value for i, value in previous.get("outcomes", {}).items() if i in admitted})
            self.plan, self.criteria = previous["plan"], previous["criteria"]
            self.acceptance = previous.get("acceptance", [])
            self.milestones = previous.get("milestones", [])
            self.completed_steps = previous.get("completed_steps", [])
            self.findings = previous.get("findings", [])
            self.objective = previous["objective"]
            saved_dag = previous.get("dag")
            self.dag = DAGPlan.from_dict(saved_dag) if isinstance(saved_dag, dict) else None
            self._sync_dag_usage()
            for stage in self.stages:
                self.stage_tool_counts(stage, previous.get("outcomes", {}))
            self.mode, self.task_status, self.task_origin, self.task_declared = "structured", "active", "resumed", True
            self.plan_update_allowed = True
            self._reset_convergence()
            if previous["task_status"] == "checking":
                self.close_task("checking", "Resuming unfinished acceptance verification")
            else:
                self.phase = self.stages[self.stage_index]["phase"]
                self.current_step = self.stages[self.stage_index]["id"]
                self.active_stage()["argument_rejections"] = 0
                if self.pending_recovery():
                    self.active_stage()["rejections"] = 0
                self.enforce_stage_limit()
            self.flag("task_resumed")
        elif not self.active_stage():
            raise ValueError("No active stage")
        elif self.completion_window() is not None and name not in {"marked_current_stage_done", "marked_current_stage_partial", "stop_task", "cancel_task"}:
            raise ValueError("Completion validation only: submit done or partial, pause or cancel")
        elif name in {"retry_node", "decompose_node"}:
            node = self.pending_recovery()
            if node is None or args["node_id"] != node.id:
                raise ValueError("No matching backend-required node recovery")
            stage = self.active_stage()
            if "stage_id" in args and args["stage_id"] != stage["id"]:
                raise ValueError(f"Recovery stage_id must be {stage['id']}")
            action = "retry" if name == "retry_node" else "decompose"
            options = self.dag.recovery_options(node.id)
            if action not in options:
                raise ValueError(f"{action} unavailable; allowed recovery options: {options}")
            if action == "decompose":
                children = args["children"]
                if not isinstance(children, list) or not MIN_RECOVERY_CHILDREN <= len(children) <= MAX_RECOVERY_CHILDREN:
                    raise ValueError("decompose_node requires 2–3 child tasks")
                child_schema = schema["properties"]["children"]["items"]
                for child in children:
                    if not isinstance(child, dict):
                        raise ValueError("Each decomposition child must be an object")
                    missing = set(child_schema["required"]) - set(child)
                    unknown = set(child) - set(child_schema["properties"])
                    if missing or unknown:
                        raise ValueError(f"Decomposition child: missing {sorted(missing)}; unknown {sorted(unknown)}")
                self.dag_action("decompose", node.id, children=children)
            else:
                self.dag_action("retry", node.id)
            stage["rejections"] = 0
            self.checkpoint()
            return self.schedule_dag() or self.task_state()
        elif name == "update_task":
            if self.dag is not None and "steps" in args:
                raise ValueError("Cannot replace DAG stages with a linear plan")
            if not self.plan_update_allowed:
                raise ValueError("Task revision requires a user append or resumed new turn")
            prefix = self.stages[:self.stage_index + 1]
            pending = make_stages(args["steps"], minimum=0) if "steps" in args else self.stages[self.stage_index + 1:]
            if (len(prefix) + len(pending) > MAX_PLAN_STAGES or {s["id"] for s in prefix} & {s["id"] for s in pending}
                    or sum(s["phase"] == "explore" for s in prefix + pending) > 1):
                raise ValueError("Revision must preserve unique prior/current stages, one exploration stage and maximum 6 stages")
            if self.dag is None and "steps" in args:
                cap_stage_budgets(pending, GLOBAL_TOOL_BUDGET - sum(s["budget"] for s in prefix))
            objective = bounded_text(args.get("objective", self.objective), 16000)
            criteria = bounded_list(args.get("success_criteria", self.criteria))
            checks = validate_checks(args.get("acceptance", self.acceptance))
            if not objective or not any(criteria):
                raise ValueError("Objective and criteria required")
            self.stages = prefix + pending
            self.plan = [s["title"] for s in self.stages]
            self.objective, self.criteria, self.acceptance = objective, criteria, list(checks)
            self.plan_update_allowed = False
        elif name == "marked_current_stage_partial":
            stage = self.active_stage()
            if args["stage_id"] != stage["id"]:
                raise TaskArgumentError("Stage ID does not match current stage; use " + stage["id"])
            summary = bounded_text(args["summary"])
            if not summary:
                raise ValueError("Provide the unfinished work summary")
            if self.dag is not None:
                node = self.active_dag_node()
                if node is None or args.get("node_id") != node.id:
                    raise ValueError("Partial report requires the active DAG node_id")
                return self._recover_node(node, summary, source="model")
            return self.advance_stage("forced_partial", summary, source="model")
        elif name in {"task_checkpoint", "marked_current_stage_done"}:
            stage = self.active_stage()
            if args["stage_id"] != stage["id"]:
                raise TaskArgumentError("Stage ID does not match current stage; use " + stage["id"])
            summary = bounded_text(args["summary"])
            ids = bounded_list(args.get("evidence_ids", []))
            if not summary:
                raise TaskArgumentError("A nonempty summary is required")
            if name == "task_checkpoint" and any(i not in self.outcomes for i in ids):
                raise TaskArgumentError("Checkpoint evidence must cite known tool receipts")
            if name == "marked_current_stage_done":
                node = self.active_dag_node()
                if self.dag is not None and (node is None or args.get("node_id") != node.id):
                    raise TaskArgumentError("Completion requires active DAG node_id: " + (node.id if node else "none"))
                ids = self.resolve_completion_evidence(ids)
                verification = self._validate_completion(stage, node, ids)
                if self.dag is not None:
                    requirements = bounded_list(args.get("satisfied_requirements", []))
                    if not set(node.requirements) <= set(requirements):
                        raise TaskArgumentError("Acknowledge satisfied requirements: " + canonical(node.requirements))
                    if node.requirements and not ids:
                        raise ValueError("Node requirements need tool evidence")
                    self.dag.finish(node.id, "completed", {**node.result, "summary": summary,
                                    "evidence_ids": ids, "satisfied_requirements": requirements,
                                    "completion_verification": verification})
                    self._dag_event("node_finished", "completed", node,
                                    f"Node {node.id} finished with status completed; {summary}")
                    stage["rejections"] = 0
                    stage["argument_rejections"] = 0
                    self.checkpoint()
                    return self.schedule_dag() or self.task_state()
                stage["completion_verification"] = verification
                return self.advance_stage("done", summary, ids)
            if sum(m["stage_id"] == stage["id"] and not m["automatic"] for m in self.milestones) >= MAX_MANUAL_CHECKPOINTS_PER_STAGE:
                raise ValueError("Maximum 3 explicit checkpoints per stage")
            self.milestone(summary, bounded_text(args["next_action"]), ids)
        elif name == "stop_task":
            reason = bounded_text(args["reason"])
            if not reason:
                raise ValueError("Provide a pause reason")
            self.milestone(reason, automatic=True, persist=False)
            self.close_task("paused", reason)
        elif name == "cancel_task":
            if not cancellation_approved:
                raise ValueError("Early cancellation requires user approval")
            reason = bounded_text(args["reason"])
            if not reason:
                raise ValueError("Provide a cancellation reason")
            self.milestone(reason, automatic=True, persist=False)
            self.close_task("cancelled", reason)
        else:
            raise ValueError("Mark each stage done; use stop_task or request cancellation if blocked")
        self.checkpoint()
        return self.task_state()

    def apply_verification(self, checks, semantic_review=None):
        """Compute terminal status once, with semantic review as a secondary signal."""
        self.verification_results = checks
        self.verified = bool(checks) and all(c.get("status") == "passed" for c in checks)
        all_done = all(s["status"] == "done" for s in self.stages)
        details = {}
        if semantic_review is not None:
            verdict = semantic_review.get("status")
            if verdict not in {"supported", "contradicted", "insufficient", "unavailable", "skipped"}:
                semantic_review = {"status": "unavailable", "reason": "Invalid reviewer result"}
                verdict = "unavailable"
            self.flag("semantic_review_" + verdict)
            details["semantic_review"] = semantic_review
        else:
            verdict = None
        if self.verified:
            self.active_flags.discard("acceptance_failed")
            details["acceptance_checks_passed"] = True
        if checks and not self.verified:
            self.flag("acceptance_failed")
            status, reason = "partial", "Final acceptance checks failed"
        elif not all_done:
            status, reason = "partial", "Earlier partial stages preserved"
        elif verdict == "contradicted" and not self.verified:
            # A cited negative assessment plus the absence of independent
            # deterministic checks warrants a conservative partial result.
            self.flag("semantic_review_unresolved")
            status, reason = "partial", "Semantic contradiction without passing deterministic checks"
        elif verdict == "contradicted":
            self.flag("semantic_review_conflict")
            status, reason = "completed", "Deterministic checks passed; semantic contradiction flagged for review"
        elif self.verified:
            status, reason = "completed", "Final stage and acceptance checks passed"
        elif semantic_review is not None:
            status, reason = "completed", "Final stages completed; no explicit deterministic acceptance checks"
        else:
            # Preserve the existing explicit-check API for callers with no review.
            self.flag("acceptance_failed")
            status, reason = "partial", "Final acceptance checks failed"
        self.close_task(status, reason, details=details)
        return {"passed": self.verified, "checks": checks, **details}

    def prepare(self, messages, tools=(), context_size=None, reserve=CONTEXT_RESERVE_TOKENS):
        """Measure context pressure without projecting or rewriting history.

        Native inference engines own all prefix/KV caching. A worker that
        exceeds its configured capacity is stopped by the shared client.
        """
        estimated = estimate_prompt_tokens(messages, tools)
        self.context_estimate = estimated
        if type(context_size) is int and context_size > 0 and estimated + reserve > context_size:
            self.flag("context_pressure")
        else:
            self.active_flags.discard("context_pressure")
        self.checkpoint()
        return messages


def estimate_prompt_tokens(messages, tools=()):
    """Advisory estimate; do not count base64 image bytes as text tokens."""
    def cost(message):
        content = message.get("content")
        if isinstance(content, list):
            return estimate_tokens({**message, "content": [
                {"type": "image_url", "image_url": {"url": "[image]"}} if
                isinstance(item, dict) and item.get("type") == "image_url" else item
                for item in content]}) + 1024
        return estimate_tokens(message)
    return sum(cost(message) for message in messages) + estimate_tokens(tools)


def task_directory():
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home()/".local/state")
    return root/"personal-assistant"/"tasks"


def main_journal():
    return task_directory()/(uuid.uuid4().hex+".json")


def atomic_json(journal, value):
    journal.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, path = tempfile.mkstemp(prefix=".task-", dir=journal.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            json.dump(value, f, ensure_ascii=False, default=str)
        os.replace(path, journal)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def rebind_task_context(previous, saved):
    if not previous or previous == saved:
        return
    with _journal_lock:
        _context_aliases[previous] = saved
        for path in task_directory().glob("*.json"):
            try:
                if path.is_symlink():
                    continue
                state = json.loads(path.read_text(encoding="utf8"))
                if state.get("context_id") == previous:
                    state["context_id"] = saved
                    atomic_json(path, state)
            except (OSError, ValueError, AttributeError):
                log.warning("Cannot rebind task checkpoint %s", path.name)


def delete_task_context(context_id):
    with _journal_lock:
        for path in task_directory().glob("*.json"):
            try:
                if not path.is_symlink() and json.loads(path.read_text(encoding="utf8")).get("context_id") == context_id:
                    (path.parent / "tool_journals" / (path.stem + ".jsonl")).unlink(missing_ok=True)
                    path.unlink()
            except (OSError, ValueError, AttributeError):
                log.warning("Cannot remove task checkpoint %s", path.name)
