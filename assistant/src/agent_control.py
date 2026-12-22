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
from agent_protocol import CHECK_SCHEMA, validate_checks
from reasoning_capabilities import MENU_EFFORTS

log = logging.getLogger(__name__)
_journal_lock = threading.RLock()
_context_aliases = {}
EFFORTS = MENU_EFFORTS
LEVELS = {"routine": ("low", 256), "explore": ("low", 768),
          "implement": ("medium", 2048), "diagnose": ("high", 4096),
          "recover": ("xhigh", 8192), "plan": ("high", 4096),
          "verify": ("low", 512), "finalize": ("low", 512)}
CONTROL_NAMES = {"begin_task", "update_task", "complete_task", "read_task_observation"}
READABLE = {"sandbox_exec", "repo_inspect", "swarm_exec", "web_call", "memory_call",
            "search_current_chat", "get_chat_turn", "read_task_observation"}
# Routing evidence is intentionally separate from health/progress counters.
# Research, memory lookups, approval prompts and status polling are zero-weight.
ROUTING_WEIGHTS = {"sandbox_exec": 3, "swarm_exec": 3, "repo_inspect": 2,
                   "desktop_act": 1, "request_package": 1,
                   "delegate_worker": 2, "delegate_workers": 2}
ROUTING_EXECUTION = {"sandbox_exec", "swarm_exec"}

META = CONTROL_NAMES | {"report_progress", "finish_task", "workers_status",
                       "peer_assignment", "ask_worker", "reply_worker", "worker_messages"}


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


def obj_schema(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(required), "additionalProperties": False}}}


STR = {"type": "string"}
STRINGS = {"type": "array", "items": STR}
TASK_TOOLS = [
    obj_schema("begin_task", "Start a substantial multi-step task; no workers are created. "
               "Set goal, plan and success criteria. Do not use for simple questions or actions.",
               {"objective": STR, "steps": STRINGS, "success_criteria": STRINGS,
                "acceptance": {"type": "array", "items": CHECK_SCHEMA, "description": "Optional checks in the MAIN sandbox, not worker candidate."},
                "resume_latest": {"type": "boolean", "description": "Only if the user asks to continue an earlier task in this conversation; restore the latest incomplete checkpoint."}}, ("objective",)),
    obj_schema("update_task", "Update the active task at a meaningful milestone, not every round. "
               "Record findings, current step or unresolved blockers; phase is optional.",
               {"phase": {"type": "string", "enum": list(LEVELS)}, "current_step": STR,
                "findings": STRINGS, "blockers": STRINGS, "completed_steps": STRINGS}),
    obj_schema("complete_task", "Mark a structured task completed, partial or blocked. "
               "Cite actual tool call IDs for verification; claims alone are not proof. Then answer the user.",
               {"status": {"type": "string", "enum": ["completed", "partial", "blocked"]},
                "evidence_ids": STRINGS, "summary": STR}, ("status", "summary")),
]
OBSERVATION_TOOL = obj_schema("read_task_observation", "Read a previously archived observation from this task only. "
                              "Use the observation ID in its compacted result; offset and limit are characters.",
                              {"observation_id": STR, "offset": {"type": "integer"},
                               "limit": {"type": "integer"}}, ("observation_id",))


@dataclass(frozen=True)
class Thresholds:
    routing_score: int = 12
    routing_mixed_bonus: int = 6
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
    context_tokens: int = 24000
    preserve_recent: int = 8


def bounded_text(value, size=2000):
    if not isinstance(value, str) or len(value) > size:
        raise ValueError("Invalid task text")
    return value.strip()


def bounded_list(value):
    if not isinstance(value, list) or len(value) > 24:
        raise ValueError("Expected at most 24 task items")
    return [bounded_text(v) for v in value]


class AgentControl:
    def __init__(self, objective, *, worker=False, journal=None, thresholds=None, context_id=None):
        self.id = Path(journal).stem if journal and not worker else uuid.uuid4().hex
        self.worker = worker
        self.context_id = context_id
        self.observed_paths = set()
        self.last_policy = None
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
        self.started = time.monotonic()
        self.flags = set()
        self.active_flags = set()
        self.events = deque(maxlen=128)
        self.call_counts = Counter()
        self.routing_counts = Counter()
        self.routing_recent = deque(maxlen=self.thresholds.routing_window)
        self.result_counts = Counter()
        self.outcomes = {}
        self.seen = set()
        self.last_notice = None
        self.last_signal_round = -10
        self.revision = 0
        self.completion = None
        self.verified = False
        self.projection = {}
        self.observations = {}
        self.compactions = 0
        self.prefix_chars = 0
        self._previous_prefix = []
        self.journal = Path(journal) if journal else None
        self.current_round_chars = 0
        self.current_usage = None
        self.resumed_from = None
        self.route_initial()

    def snapshot(self):
        # This is a heuristic health indicator, NOT a calibrated probability of correctness.
        confidence = max(0, min(100, 90 - 12 * self.consecutive_failures
                                 - 8 * len(self.active_flags & {"repeated_action", "repeated_observation", "stagnation"})
                                 - 20 * ("acceptance_failed" in self.active_flags)
                                 - 10 * ("inference_failed" in self.active_flags)
                                 - 5 * len(self.active_flags & {"tool_timeout", "context_pressure", "tool_output_truncated", "unverified_completion"})
                                 + (10 if self.verified else 0)))
        return dict(id=self.id, context_id=self.context_id, resumed_from=self.resumed_from, last_policy=self.last_policy,
                    reasoning_capabilities=self.effort_capabilities, effective_effort_ceiling=self.effective_effort_ceiling,
                    context_estimate=self.context_estimate, observed_paths=sorted(self.observed_paths), mode=self.mode, phase=self.phase, objective=self.objective,
                    revision=self.revision, task_declared=self.task_declared, task_origin=self.task_origin,
                    routing=self.routing_snapshot(), plan=self.plan, criteria=self.criteria, current_step=self.current_step,
                    acceptance=self.acceptance, verification_results=self.verification_results, finalized=self.finalized,
                    findings=self.findings, blockers=self.blockers, completed_steps=self.completed_steps,
                    rounds=self.rounds, tool_calls=self.calls, generated_tokens=self.generated,
                    measured_usage_rounds=self.usage_rounds, prompt_tokens=self.last_prompt_tokens,
                    cached_tokens=self.cached_tokens, failures=self.failures,
                    consecutive_failures=self.consecutive_failures, flags=sorted(self.flags),
                    active_flags=sorted(self.active_flags), health_score=confidence,
                    last_progress_round=self.last_progress_round, elapsed_seconds=round(time.monotonic()-self.started, 2),
                    outcomes=dict(list(self.outcomes.items())[-64:]), completion=self.completion,
                    verified=self.verified, compactions=self.compactions, matching_prefix_components=self.prefix_chars,
                    events=list(self.events))

    def checkpoint(self):
        if self.journal is None or self.mode == "direct":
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
        self.revision += 1
        self.task_declared = False
        self.task_origin = None
        self.routing_counts.clear()
        self.routing_recent.clear()
        self.objective = (self.objective + "\nUser update: " + text)[-16000:]
        self.completion = None
        self.verified = False
        self.criteria, self.plan, self.completed_steps = [], [], []
        self.acceptance, self.verification_results = [], []
        self.current_step = ""
        self.active_flags.clear()
        self.consecutive_failures = 0
        self.last_progress_round = self.rounds
        self.phase = "plan"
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
        signature = digest([name, {k: v for k, v in args.items() if k != "summary"}])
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
        # Count actual attempted tool operations, not merely requests rejected by the
        # dispatch gate, approval denials or cancellation. Failed real executions still
        # carry complexity evidence. Meta tools never increase routing score.
        rejected = d.get("error") in ("invalid_arguments", "invalid_control_arguments",
                                     "task_control_failed", "unknown_tool") if isinstance(d.get("error"), str) else False
        if name not in META and not cancelled and not denied and not rejected:
            self.routing_recent.append(name)
            self.routing_counts[name] += 1
        if name not in META:
            for key in ("path", "paths", "file", "files"):
                paths = args.get(key, [])
                if isinstance(paths, str):
                    paths = [paths]
                if isinstance(paths, list):
                    self.observed_paths.update(p[:1024] for p in paths if isinstance(p, str) and len(self.observed_paths) < 128)
            if self.completion is not None:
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
                                  "cancelled": bool(cancelled), "exit_code": code if type(code) is int else None,
                                  "round": self.rounds, "revision": self.revision}
        self.evaluate()
        self.checkpoint()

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
        # Generic latency/volume/failure signals remain available for diagnostics and
        # convergence, but are not evidence of an implementation task by themselves.
        routing = self.routing_snapshot()
        if routing["mixed_bonus"]:
            self.flag("mixed_execution_inspection")
        else:
            self.active_flags.discard("mixed_execution_inspection")
        if self.mode == "lightweight" and not self.worker and routing["score"] >= t.routing_score:
            self.mode, self.phase = "structured", "plan"
            self.flag("routing_score_threshold")
            self.flag("auto_escalated")
            self.events.append({"round": self.rounds, "signal": "weighted_routing", **routing})

    def routing_snapshot(self):
        base = sum(ROUTING_WEIGHTS.get(name, 0) * count for name, count in self.routing_counts.items())
        recent = set(self.routing_recent)
        mixed = bool(recent & ROUTING_EXECUTION and "repo_inspect" in recent)
        bonus = self.thresholds.routing_mixed_bonus if mixed else 0
        return {"score": base + bonus, "base": base, "mixed_bonus": bonus,
                "threshold": self.thresholds.routing_score, "tool_counts": dict(self.routing_counts),
                "recent_window": self.thresholds.routing_window,
                "recent_tools": list(self.routing_recent)}

    def route_initial(self):
        """High-precision early routing; runtime thresholds cover uncertain requests."""
        if self.worker or self.task_declared or self.mode == "structured":
            return
        prompt = self.objective.lower()
        # Explicit deliverable + source changes, or several concrete change requests.
        # Avoid turning ordinary questions about implementation into execution tasks.
        if re.match(r"\s*(?:how (?:would|could|can|does|do|should)|what (?:is|are)|why|can you explain)\b", prompt):
            return
        actions = set(re.findall(r"\b(?:implement|patch|fix|refactor|customize|modify|update|add|change|redesign|build|collect)\b", prompt))
        software = re.search(r"\b(?:backend|frontend|repository|code|module|tool|graph|app|tests|source|implementation)\b", prompt)
        artifact = (re.search(r"\b(?:output|return|provide|generate|create|prepare|deliver)\b[^\n.]{0,100}\bpatch\b", prompt)
                    or re.search(r"\b(?:output|return|provide|generate|create|prepare|deliver)\b[^\n]{0,100}\.patch\b", prompt))
        if software and ((artifact and actions) or (len(prompt) >= 300 and len(actions) >= 3)):
            self.mode, self.phase = "structured", "plan"
            self.flag("initial_task_route")

    def initialization_required(self):
        return not self.worker and self.mode == "structured" and not self.task_declared

    def initialization_tools(self):
        """A single portable schema, not an engine-specific forced-tool API."""
        import copy
        schema = copy.deepcopy(TASK_TOOLS[0])
        schema["function"]["description"] = (
            "Required task initialization. Reuse all work already done. "
            "Record only remaining steps and explicit success criteria; do not restart work."
        )
        schema["function"]["parameters"]["required"] = ["objective", "steps", "success_criteria"]
        return [schema]

    def initialize_from_model(self, calls):
        """Accept only an exact standalone declaration containing meaningful planning."""
        if not self.initialization_required():
            raise ValueError("No pending task initialization")
        if len(calls) != 1 or (calls[0].get("function") or {}).get("name") != "begin_task":
            raise ValueError("Required standalone begin_task was not returned")
        args = json.loads(calls[0]["function"].get("arguments") or "{}")
        if not isinstance(args, dict) or not any(bounded_list(args.get("steps", []))) or not any(bounded_list(args.get("success_criteria", []))):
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
        result = self.control("begin_task", {
            "objective": self.objective.strip() or "Complete the current user request",
            "steps": ["Review existing evidence and remaining requirements",
                      "Carry out the remaining authorized work",
                      "Verify the result and report any unmet requirements"],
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

    def should_stop(self):
        if (self.calls and self.rounds - self.last_progress_round >= self.thresholds.stop_no_progress
                and self.active_flags & {"repeated_observation", "consecutive_failures"}):
            self.flag("convergence_stop")
            return True
        return False

    def decision(self, effort, cap, enabled=True, final=False, capabilities=None):
        policy = self._decision(effort, cap, enabled, final)
        if capabilities is not None:
            self.effort_capabilities = capabilities.snapshot()
            self.effective_effort_ceiling = capabilities.ceiling(effort)
            if capabilities.levels is None:
                self.flag("reasoning_capabilities_unknown")
            else:
                self.active_flags.discard("reasoning_capabilities_unknown")
            if policy["reasoning_effort"] == "none":
                policy = capabilities.off_fields()
            else:
                selected = capabilities.choose(policy["reasoning_effort"], effort)
                if selected is None:
                    self.flag("no_supported_effort_under_ceiling")
                    policy = capabilities.off_fields()
                else:
                    self.active_flags.discard("no_supported_effort_under_ceiling")
                    policy["reasoning_effort"] = selected
        self.last_policy = policy
        return policy

    def _decision(self, effort, cap, enabled=True, final=False):
        # First call uses the selected ceilings: a direct response may require deep reasoning.
        if not enabled:
            return {"reasoning_effort": "none", "thinking_budget_tokens": 0}
        upper = effort if effort in EFFORTS else "low"
        upper_cap = cap if type(cap) is int and cap >= -1 else -1
        if self.rounds <= 1 and not self.calls and not final and not self.worker and self.mode == "direct":
            # Only high-precision trivial requests are downshifted before any model output.
            if re.fullmatch(r"(hi|hello|hey|thanks|thank you|ok|okay)[!. ]*", self.objective.strip(), re.I):
                level = "low"
                budget = 256 if upper_cap == -1 else min(256, upper_cap)
            elif (len(self.objective) <= 100 and
                  re.fullmatch(r"(what (?:is|are)|define|what does) [^?!.;\n]+[?]?", self.objective.strip(), re.I)
                  and not re.search(r"\b(prove|derive|compare|analyze|analyse|debug|implement|current|latest|today|my|our)\b", self.objective, re.I)):
                level = EFFORTS[min(EFFORTS.index(upper), EFFORTS.index("medium"))]
                budget = 2048 if upper_cap == -1 else min(2048, upper_cap)
            else:
                level, budget = upper, upper_cap
        else:
            phase = ("finalize" if final or self.completion else
                     "recover" if self.active_flags & {"stagnation", "consecutive_failures", "repeated_observation", "acceptance_failed"}
                     else self.phase)
            level, budget = LEVELS.get(phase, LEVELS["plan"])
            level = EFFORTS[min(EFFORTS.index(upper), EFFORTS.index(level))]
            if upper_cap >= 0:
                budget = min(upper_cap, budget)
        if budget == 0:
            return {"reasoning_effort": "none", "thinking_budget_tokens": 0}
        return {"reasoning_effort": level, "thinking_budget_tokens": budget}

    def notice(self):
        actionable = sorted(self.active_flags & {"auto_escalated", "consecutive_failures", "stagnation",
                                                "repeated_observation", "tool_timeout", "user_update"})
        if not actionable:
            self.last_notice = None
            return None
        signature = (tuple(actionable), self.revision)
        if signature == self.last_notice or self.rounds-self.last_signal_round < 2:
            return None
        self.last_notice = signature
        self.last_signal_round = self.rounds
        text = "Backend signals (heuristic, not proof): " + ", ".join(actionable) + ". "
        if "auto_escalated" in actionable and not self.worker:
            text += f"Weighted routing score {self.routing_snapshot()['score']}/{self.thresholds.routing_score}; the backend requires initialization before further work. "
        if set(actionable) & {"consecutive_failures", "stagnation", "repeated_observation", "tool_timeout"}:
            text += "Avoid repeating unchanged failed actions. Inspect concrete error evidence, narrow scope or report a blocker. "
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
                if candidate.stat().st_size > 2_000_000:
                    continue
                previous = json.loads(candidate.read_text(encoding="utf8"))
                if previous.get("context_id") != self.context_id or previous.get("mode") != "structured":
                    continue
                if (previous.get("completion") or {}).get("status") == "completed":
                    continue
                return previous
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        raise ValueError("No incomplete checkpoint found for this conversation")

    def control(self, name, args):
        if not isinstance(args, dict):
            raise ValueError("Expected object")
        allowed = {
            "begin_task": {"objective", "steps", "success_criteria", "acceptance", "resume_latest"},
            "update_task": {"phase", "current_step", "findings", "blockers", "completed_steps"},
            "complete_task": {"status", "evidence_ids", "summary"},
            "read_task_observation": {"observation_id", "offset", "limit"}}
        if name not in allowed or set(args) - allowed[name]:
            raise ValueError("Unknown task control or argument")
        if name == "read_task_observation":
            return self.read_observation(**args)
        if self.worker:
            raise ValueError("Worker assignment is managed by coordinator")
        if name == "begin_task":
            objective = bounded_text(args.get("objective"), 16000)
            if not objective:
                raise ValueError("Empty objective")
            resume = args.get("resume_latest", False)
            if type(resume) is not bool:
                raise ValueError("resume_latest must be boolean")
            if self.task_declared and self.task_origin != "backend":
                raise ValueError("Task already started; use update_task")
            previous = self.resume_latest() if resume else {}
            plan, criteria = bounded_list(args.get("steps", previous.get("plan", []))), bounded_list(args.get("success_criteria", previous.get("criteria", [])))
            checks = validate_checks(args.get("acceptance", previous.get("acceptance", [])))
            if previous:
                self.resumed_from = previous.get("id")
                self.findings = bounded_list(previous.get("findings", []))
                self.blockers = bounded_list(previous.get("blockers", []))
                self.completed_steps = bounded_list(previous.get("completed_steps", []))
                self.current_step = bounded_text(previous.get("current_step", ""))
                self.flag("task_resumed")
            self.task_declared = True
            self.task_origin = "model"
            self.objective, self.plan, self.criteria = objective, plan, criteria
            self.acceptance, self.verification_results = list(checks), []
            self.mode, self.phase = "structured", "plan"
            self.completion, self.verified = None, False
        elif not self.task_declared:
            raise ValueError("No initialized task; use begin_task")
        elif name == "update_task":
            phase = args.get("phase", self.phase)
            if phase not in LEVELS and phase != self.phase:
                raise ValueError("Unknown phase")
            current = bounded_text(args.get("current_step", self.current_step))
            findings = bounded_list(args.get("findings", []))
            blockers = bounded_list(args.get("blockers", self.blockers))
            completed = bounded_list(args.get("completed_steps", []))
            self.phase, self.current_step, self.blockers = phase, current, blockers
            self.findings = list(dict.fromkeys(self.findings + findings))[-24:]
            self.completed_steps = list(dict.fromkeys(self.completed_steps + completed))[-24:]
        else:
            status = args.get("status")
            if status not in {"completed", "partial", "blocked"}:
                raise ValueError("Invalid completion status")
            summary = bounded_text(args.get("summary"))
            ids = bounded_list(args.get("evidence_ids", []))
            if any(i not in self.outcomes for i in ids):
                raise ValueError("Unknown evidence ID")
            positive = [i for i in ids if self.outcomes[i]["exit_code"] == 0 and
                        self.outcomes[i]["revision"] == self.revision and
                        not any(self.outcomes[i][k] for k in ("failed", "denied", "cancelled"))]
            # A successful command is evidence, not proof all semantic criteria passed.
            if status == "completed" and (self.consecutive_failures or any(
                    self.outcomes[i]["failed"] for i in ids)):
                return {"error": "unresolved_failure", "instruction": "Repair or report partial/blocked."}
            self.completion = {"status": status, "summary": summary, "evidence_ids": ids,
                               "successful_command_ids": positive, "criteria_verified": False}
            self.phase = "finalize"
        self.checkpoint()
        return {"task_id": self.id, "mode": self.mode, "task_origin": self.task_origin, "phase": self.phase, "completion": self.completion,
                "plan": self.plan, "criteria": self.criteria, "acceptance": self.acceptance,
                "current_step": self.current_step, "findings": self.findings, "blockers": self.blockers,
                "completed_steps": self.completed_steps, "resumed_from": self.resumed_from,
                "flags": sorted(self.active_flags)}

    def apply_verification(self, checks):
        self.verification_results = checks
        self.verified = bool(checks) and all(c.get("status") == "passed" for c in checks)
        if self.verified:
            self.active_flags.discard("acceptance_failed")
            if self.completion:
                self.completion["acceptance_checks_passed"] = True
        else:
            self.flag("acceptance_failed")
            self.phase = "diagnose"
            self.completion = None
        self.checkpoint()
        return {"passed": self.verified, "checks": checks}

    def read_observation(self, observation_id, offset=0, limit=8000):
        if not isinstance(observation_id, str) or observation_id not in self.observations:
            raise ValueError("Unknown observation in this task")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 16000:
            raise ValueError("Invalid observation page")
        raw = self.observations[observation_id]
        return {"observation_id": observation_id, "content": raw[offset:offset+limit],
                "next_offset": offset+limit if offset+limit < len(raw) else None}

    def prepare(self, messages, tools=(), context_size=None, reserve=4096):
        """Project old large tool outputs only. Never drop user instructions or tool-call pairs.
        Keep projections sticky across rounds until another deliberate compaction.
        """
        # Tool IDs are matched against actual assistant tool calls, not untrusted output.
        names = {c.get("id"): (c.get("function") or {}).get("name")
                 for m in messages if m.get("role") == "assistant" for c in (m.get("tool_calls") or [])}
        def projected():
            return [{**m, "content": self.projection[m["tool_call_id"]]} if
                    m.get("role") == "tool" and m.get("tool_call_id") in self.projection else m
                    for m in messages]
        # Estimates are advisory; image URLs and templates prevent exact token accounting here.
        limit = self.thresholds.context_tokens
        if type(context_size) is int and context_size > 0:
            limit = min(limit, max(1024, context_size-reserve))
        view = projected()
        def cost(m):
            content = m.get("content")
            if isinstance(content, list):
                return estimate_tokens({**m, "content": [
                    {"type": "image_url", "image_url": {"url": "[image]"}} if
                    isinstance(x, dict) and x.get("type") == "image_url" else x for x in content]}) + 1024
            return estimate_tokens(m)
        estimated = sum(cost(m) for m in view) + estimate_tokens(tools)
        if estimated > limit:
            changed = False
            for m in messages[:-self.thresholds.preserve_recent]:
                i, raw = m.get("tool_call_id"), m.get("content")
                if m.get("role") != "tool" or i in self.projection or names.get(i) not in READABLE:
                    continue
                if not isinstance(raw, str) or len(raw) < 1600:
                    continue
                self.observations[i] = raw
                self.projection[i] = canonical({"archived_observation": i, "tool": names[i],
                    "preview": raw[:550] + "\n...\n" + raw[-550:],
                    "instruction": "Use read_task_observation for exact details."})
                changed = True
                estimated -= max(0, estimate_tokens(raw)-estimate_tokens(self.projection[i]))
                if estimated <= int(limit*.75):
                    break
            if changed:
                self.compactions += 1
                self.flag("context_compacted")
                view = projected()
            if estimated > limit:
                self.flag("context_pressure")
        else:
            self.active_flags.discard("context_pressure")
        self.context_estimate = estimated
        prefix = [digest(tools)] + [digest(m) for m in view]
        # Diagnostic only: matching complete message count is not engine token/KV hit rate.
        self.prefix_chars = next((i for i, (a,b) in enumerate(zip(prefix,self._previous_prefix)) if a != b),
                                 min(len(prefix),len(self._previous_prefix)))
        self._previous_prefix = prefix
        self.checkpoint()
        return view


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
                    path.unlink()
            except (OSError, ValueError, AttributeError):
                log.warning("Cannot remove task checkpoint %s", path.name)
