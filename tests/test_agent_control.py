import json
import sys
import tempfile
import unittest
from pathlib import Path
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl, EFFORTS, LEVELS, Thresholds


def stage(ident, phase="implement", priority=0):
    return {"id": ident, "title": ident, "phase": phase, "priority": priority}


def plan():
    return [stage("write"), stage("test", "verify", 2)]


class AdaptiveControlTests(unittest.TestCase):
    def test_all_policy_ceilings(self):
        for worker, effort, cap, phase in product((False, True), EFFORTS, (-1, 0, 128, 8192), LEVELS):
            c = AgentControl("Implement a module", worker=worker)
            c.begin_round()
            c.begin_round()
            c.phase = phase
            policy = c.decision(effort, cap)
            selected = policy["reasoning_effort"]
            budget = policy["thinking_budget_tokens"]
            self.assertEqual(selected, effort)
            self.assertTrue(256 <= budget <= 8192)
            self.assertEqual(AgentControl("Work").decision(effort, enabled=False)["thinking_budget_tokens"], 0)
        c = AgentControl("hello")
        c.begin_round()
        self.assertEqual(c.decision("high", 8192)["thinking_budget_tokens"], 256)
        c = AgentControl("Prove a nontrivial theorem")
        c.begin_round()
        self.assertEqual(c.decision("high", 8192)["thinking_budget_tokens"], 8192)
        self.assertEqual(c.mode, "direct")

    def test_runtime_escalation_and_convergence(self):
        c = AgentControl("Fix tests", thresholds=Thresholds(rounds=99, calls=3, routing_score=10, no_progress=3, stop_no_progress=5))
        for i in range(5):
            c.begin_round()
            c.observe("sandbox_exec", str(i), {"command": "pytest"}, {"exit_code": 1, "stderr": "bad"})
        self.assertEqual(c.mode, "structured")
        self.assertTrue({"sandbox_exec_failed", "consecutive_failures", "repeated_action",
                         "repeated_observation", "tool_call_threshold", "stagnation",
                         "auto_escalated"} <= c.flags)
        self.assertTrue(c.should_stop())
        before = c.snapshot()["health_score"]
        c.observe("sandbox_exec", "fixed", {"command": "pytest"}, {"exit_code": 0})
        self.assertFalse(c.should_stop())
        self.assertGreater(c.snapshot()["health_score"], before)
        self.assertEqual(c.failures, 5)
        c.observe("sandbox_exec", "fixed", {}, {"error": "duplicate id"})
        self.assertEqual(c.calls, 6)

    def test_pre_task_routing_receipts(self):
        c = AgentControl("Inspect repository")
        read = c.observe("repo_inspect", "read", {}, {})
        self.assertIn("inspection +1; score: 1/20; remaining routing budget: 19 points", read)
        compile = c.observe("sandbox_exec", "compile", {"command": "pytest"}, {"exit_code": 1})
        self.assertIn("test/compile +2; score: 3/20; remaining routing budget: 17 points", compile)
        edit = c.observe("sandbox_exec", "edit", {"command": "touch file"}, {"exit_code": 0})
        self.assertIn("modify file +3; mixed bonus +3; score: 9/20; remaining routing budget: 11 points", edit)
        denied = c.observe("sandbox_exec", "denied", {"command": "touch other"}, {"status": "denied"})
        self.assertIn("not scored +0; score: 9/20", denied)
        self.assertIsNone(c.observe("repo_inspect", "read", {}, {}))
        self.assertEqual(c.routing_snapshot()["score"], 9)

    def test_receipts_account_for_expiry_and_sticky_escalation(self):
        c = AgentControl("Investigate", thresholds=Thresholds(routing_window=2, routing_score=7))
        c.observe("repo_inspect", "read", {}, {})
        edit = c.observe("sandbox_exec", "edit", {"command": "touch a"}, {})
        self.assertIn("remaining routing budget: 0 points; begin_task required", edit)
        self.assertTrue(c.initialization_required())
        neutral = c.observe("web_call", "web", {}, {})
        self.assertIn("neutral +0; window expiry -1; mixed bonus -3; score: 3/7", neutral)
        self.assertIn("remaining routing budget: 4 points; begin_task required", neutral)
        self.assertTrue(c.initialization_required())

    def test_no_pre_task_receipts_for_workers_or_declared_tasks(self):
        worker = AgentControl("Inspect", worker=True)
        self.assertIsNone(worker.observe("repo_inspect", "read", {}, {}))
        c = AgentControl("Inspect")
        c.control("begin_task", {"objective": "Build", "steps": plan(), "success_criteria": ["works"]})
        self.assertIsNone(c.observe("sandbox_exec", "edit", {"command": "touch a"}, {}))

    def test_streak_bonus_nonstacking_and_expiry(self):
        c = AgentControl("Investigate", thresholds=Thresholds(routing_score=100, routing_window=6))
        for i in range(5):
            receipt = c.observe("repo_inspect", str(i), {}, {"stdout": str(i)})
        self.assertIn("inspection streak bonus +3; score: 8/100", receipt)
        edit = c.observe("sandbox_exec", "edit", {"command": "touch a"}, {})
        self.assertEqual(c.routing_snapshot()["score"], 11)
        self.assertEqual(c.routing_snapshot()["bonus"], 3)
        self.assertNotIn("bonus +3", edit)
        for i in range(6):
            c.observe("web_call", f"web{i}", {}, {})
        self.assertEqual(c.routing_snapshot()["score"], 0)
        for i in range(4):
            c.observe("repo_inspect", f"read{i}", {}, {})
        c.observe("web_call", "break", {}, {})
        c.observe("repo_inspect", "read-after-break", {}, {})
        self.assertEqual(c.routing_snapshot()["inspection_streak_bonus"], 0)

    def test_advisory_and_late_initialization_skip_explore(self):
        c = AgentControl("Investigate")
        for i in range(7):
            c.observe("repo_inspect", str(i), {}, {"stdout": str(i)})
        self.assertIn("call begin_task now", c.routing_advisory())
        self.assertIsNone(c.routing_advisory())
        for i in range(4):
            c.observe("sandbox_exec", f"edit{i}", {"command": f"touch f{i}"}, {})
        self.assertTrue(c.initialization_required())
        self.assertEqual(c.routing_penalty, "skip_explore")
        self.assertIn("no standalone explore stage", c.penalty_notice())
        schema = c.initialization_tools()[0]["function"]["parameters"]["properties"]["steps"]
        self.assertEqual(schema["maxItems"], 3)
        self.assertNotIn("explore", schema["items"]["properties"]["phase"]["enum"])
        with self.assertRaises(ValueError):
            c.control("begin_task", {"objective": "Build", "steps": [stage("read", "explore"), *plan()],
                                     "success_criteria": ["works"]})
        result = c.initialize_backend("invalid plan")
        self.assertEqual([s["phase"] for s in result["stages"]], ["implement", "verify", "finalize"])
        self.assertIn("late_task_initialization", result["flags"])

    def test_late_modification_only_caps_exploration(self):
        c = AgentControl("Investigate")
        for i in range(4):
            c.observe("sandbox_exec", str(i), {"command": f"touch f{i}"}, {})
        self.assertIsNotNone(c.routing_advisory())
        for i in range(4, 7):
            c.observe("sandbox_exec", str(i), {"command": f"touch f{i}"}, {})
        self.assertEqual(c.routing_penalty, "cap_explore")
        result = c.initialize_backend("fallback")
        self.assertEqual(result["stages"][0]["budget"], 5)
        self.assertEqual(result["stages"][2]["budget"], 10)

    def test_advisory_followed_by_voluntary_task_has_no_penalty(self):
        c = AgentControl("Investigate")
        for i in range(7):
            c.observe("repo_inspect", str(i), {}, {"stdout": str(i)})
        self.assertIsNotNone(c.routing_advisory())
        result = c.control("begin_task", {"objective": "Build", "steps": [stage("inspect", "explore", 1), *plan()],
                                         "success_criteria": ["works"]})
        self.assertIsNone(c.routing_penalty)
        self.assertEqual(result["stages"][0]["budget"], 18)

    def test_failed_inspections_do_not_justify_skipping_exploration(self):
        c = AgentControl("Investigate")
        for i in range(7):
            c.observe("repo_inspect", str(i), {}, {"error": "failed"})
        self.assertEqual(c.routing_snapshot()["score"], 10)
        self.assertIsNotNone(c.routing_advisory())
        for i in range(4):
            c.observe("sandbox_exec", f"edit{i}", {"command": f"touch f{i}"}, {})
        self.assertTrue(c.initialization_required())
        self.assertEqual(c.routing_penalty, "cap_explore")
        self.assertEqual(c.initialize_backend("fallback")["stages"][0]["budget"], 5)

    def test_no_penalty_without_prior_advisory_and_reset(self):
        c = AgentControl("Investigate")
        for i in range(7):
            c.observe("sandbox_exec", str(i), {"command": f"touch f{i}"}, {})
        self.assertTrue(c.initialization_required())
        self.assertIsNone(c.routing_advisory())
        self.assertIsNone(c.routing_penalty)
        c.revised("New request")
        self.assertFalse(c.routing_advised)
        self.assertIsNone(c.routing_penalty)
        self.assertEqual(c.successful_inspections, 0)

    def test_disabled_routing_blocks_task_controls(self):
        from adaptive_routing.agent_control import TASK_TOOLS, obj_schema
        from common.model_prompts import main_policy
        c = AgentControl("Implement the backend, refactor the frontend and fix the graph. "
                         "Please implement the changes and output a standalone patch. " * 3,
                         routing_enabled=False)
        self.assertFalse(c.initialization_required())
        for i in range(30):
            c.begin_round()
            self.assertIsNone(c.observe("sandbox_exec", str(i), {"command": "touch a"}, {"exit_code": 1}))
        self.assertEqual(c.mode, "lightweight")
        self.assertEqual(c.routing_snapshot()["score"], 0)
        self.assertIsNone(c.routing_advisory())
        self.assertFalse(c.should_stop())
        self.assertEqual(c.task_tools([*TASK_TOOLS, obj_schema("sandbox_exec", "", {})])[0]["function"]["name"], "sandbox_exec")
        self.assertEqual(len(c.task_tools(TASK_TOOLS)), 0)
        self.assertNotIn("begin_task", main_policy(False))
        with self.assertRaises(ValueError):
            c.control("begin_task", {"objective": "Build", "steps": plan(), "success_criteria": ["works"]})

    def test_run_setting_default_and_persistence(self):
        from common.run_settings import RunSettings
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            self.assertTrue(RunSettings(path).snapshot()["adaptive_routing"])
            RunSettings(path).update({"adaptive_routing": False, "tool_budget": 19})
            values = RunSettings(path).snapshot()
            self.assertFalse(values["adaptive_routing"])
            self.assertEqual(values["tool_budget"], 19)

    def test_distinct_signals(self):
        c = AgentControl("Investigate", thresholds=Thresholds(distinct_paths=2))
        c.begin_round()
        c.observe("sandbox_exec", "1", {}, {"timed_out": True, "stdout_truncated": True})
        c.observe("repo_inspect", "2", {"paths": ["a", "b"]}, {"error": "bad", "scan_limit": True})
        c.observe("request_package", "3", {}, {"approved": False, "error": "denied"})
        c.observe("desktop_act", "4", {}, {"cancelled": True})
        c.observe("web_call", "5", {}, {"status": {"nested": True}})
        self.assertTrue({"tool_timeout", "tool_output_truncated", "repo_inspect_failed",
                         "repository_scan_limit", "approval_denied", "tool_cancelled", "path_threshold"} <= c.flags)
        self.assertEqual(c.failures, 2)

    def test_checkpoint_verification_and_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "task.json"
            c = AgentControl("Build", journal=journal, context_id="chat")
            c.checkpoint()
            self.assertFalse(journal.exists())
            c.control("begin_task", {"objective": "Build", "steps": plan(),
                                     "success_criteria": ["works"],
                                     "acceptance": [{"type": "command", "command": "pytest"}]})
            c.begin_round()
            c.control("marked_current_stage_done", {"stage_id": "write", "summary": "implemented"})
            args = {"stage_id": "test", "summary": "run test", "command": "pytest"}
            c.charge_stage_calls([{"id": "test1", "function": {"name": "sandbox_exec", "arguments": json.dumps(args)}}], {"sandbox_exec"})
            c.observe("sandbox_exec", "test1", args, {"exit_code": 0})
            c.control("marked_current_stage_done", {"stage_id": "test", "summary": "verified", "evidence_ids": ["test1"]})
            self.assertEqual(c.task_status, "checking")
            self.assertTrue(c.apply_verification([{"status": "passed"}])["passed"])
            self.assertTrue(c.completion["acceptance_checks_passed"])
            self.assertFalse(c.completion["criteria_verified"])
            saved = json.loads(journal.read_text())
            self.assertEqual(saved["context_id"], "chat")
            self.assertTrue(saved["verified"])
            self.assertEqual(saved["stages"][0]["status"], "done")
            self.assertEqual(len(saved["milestones"]), 2)
            c.revised("Different requirement")
            self.assertFalse(c.verified)
            self.assertFalse(c.criteria)
            self.assertIsNone(c.completion)
            self.assertEqual(c.mode, "direct")
            self.assertFalse(c.initialization_required())

    def test_history_is_immutable_even_under_context_pressure(self):
        c = AgentControl("Read repository")
        raw = "header\n" + "long output\n" * 15000 + "tail"
        messages = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "request"},
            {"role": "assistant", "tool_calls": [{"id": "old", "function": {"name": "sandbox_exec"}}]},
            {"role": "tool", "tool_call_id": "old", "content": raw}]
        frozen = json.loads(json.dumps(messages))
        self.assertIs(c.prepare(messages), messages)
        self.assertGreater(c.context_estimate, 24000)
        self.assertNotIn("context_pressure", c.active_flags)
        for i in range(10):
            messages.append({"role": "assistant", "content": str(i)})
            self.assertIs(c.prepare(messages, context_size=65536), messages)
            self.assertEqual(messages[:len(frozen)], frozen)
        c.prepare(messages, context_size=1500)
        self.assertIn("context_pressure", c.active_flags)
        self.assertEqual(messages[:len(frozen)], frozen)
        c.prepare(messages, context_size=1048576)
        self.assertNotIn("context_pressure", c.active_flags)

    def test_usage_and_notice_dedup(self):
        c = AgentControl("Fix", thresholds=Thresholds(generated=20, calls=1, routing_score=3))
        c.begin_round()
        c.usage({"completion_tokens": 23, "prompt_tokens": 110, "prompt_tokens_details": {"cached_tokens": 100}})
        c.end_round()
        c.observe("sandbox_exec", "1", {"command": "touch file"}, {"exit_code": 0})
        self.assertEqual(c.generated, 23)
        self.assertEqual(c.cached_tokens, 100)
        self.assertIn("generated_token_threshold", c.flags)
        self.assertIn("auto_escalated", c.notice())
        self.assertIsNone(c.notice())

    def test_explicit_same_context_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = AgentControl("Old", journal=root/"old.json", context_id="chat-a")
            old.control("begin_task", {"objective": "Old", "steps": plan(), "success_criteria": ["works"]})
            old.control("task_checkpoint", {"stage_id": "write", "summary": "API exists", "next_action": "implement"})
            old.control("stop_task", {"reason": "pause"})
            newer = AgentControl("Continue", journal=root/"new.json", context_id="chat-a")
            result = newer.control("resume_task", {})
            self.assertEqual(result["resumed_from"], old.id)
            self.assertEqual(result["milestones"][0]["summary"], "API exists")
            self.assertTrue(newer.plan_update_allowed)
            self.assertFalse(newer.verified)
            self.assertFalse(newer.outcomes)
            outsider = AgentControl("Continue", journal=root/"other.json", context_id="chat-b")
            with self.assertRaises(ValueError):
                outsider.control("resume_task", {})

    def test_initial_route_concrete_multicomponent_patch(self):
        prompt = ("Fix graph edges so they connect vertex borders and expand the click target. "
                  "Also customize orchestrator to worker reporting edges. One more backend change: "
                  "implement collect_workers with batching arguments and patch the actual tool logic. "
                  "Use the latest app as baseline. Output only the .patch file.")
        c = AgentControl(prompt)
        self.assertTrue(c.initialization_required())
        self.assertIn("initial_task_route", c.flags)
        c.begin_round()
        self.assertEqual(c.decision("high", 8192)["thinking_budget_tokens"], 4096)
        self.assertFalse(AgentControl("How would you implement this backend patch?").initialization_required())
        self.assertFalse(AgentControl("What is adaptive inference?").initialization_required())
        self.assertFalse(AgentControl(prompt, worker=True).initialization_required())

    def test_hard_gate_after_calls_even_if_engine_reuses_ids(self):
        c = AgentControl("Help", thresholds=Thresholds(rounds=100, calls=8, routing_score=24))
        for i in range(8):
            self.assertFalse(c.initialization_required())
            c.begin_round()
            calls = [{"id": "call_0", "function": {"name": "sandbox_exec"}}]
            c.unique_call_ids(calls, c.seen)
            c.observe("sandbox_exec", calls[0]["id"], {"command": f"touch file{i}"}, {"exit_code": 0, "stdout": str(i)})
        self.assertEqual(c.calls, 8)
        self.assertTrue(c.initialization_required())
        self.assertIn("tool_call_threshold", c.flags)
        self.assertEqual([schema["function"]["name"] for schema in c.initialization_tools()], ["begin_task"])
        self.assertFalse(c.task_declared)
        with self.assertRaises(ValueError):
            c.control("complete_task", {"status": "completed", "summary": "done"})
        call = {"id": "plan", "function": {"name": "begin_task",
                "arguments": json.dumps({"objective": "Help", "steps": plan(),
                                         "success_criteria": ["working result"]})}}
        c.initialize_from_model([call])
        self.assertTrue(c.task_declared)
        self.assertEqual(c.task_origin, "model")
        self.assertFalse(c.initialization_required())
        self.assertEqual(c.calls, 8)
        self.assertIn("task_initialized_by_gate", c.flags)

    def test_gate_refusal_fallback_no_retry_or_fabricated_evidence(self):
        for response in ([], [{"id": "x", "function": {"name": "sandbox_exec", "arguments": "{}"}}],
                         [{"id": "x", "function": {"name": "begin_task", "arguments": "{}"}}],
                         [{"id": "x", "function": {"name": "begin_task", "arguments": "not json"}}]):
            c = AgentControl("Fix", thresholds=Thresholds(calls=1, routing_score=3))
            c.begin_round()
            c.observe("sandbox_exec", "existing", {"command": "touch file"}, {"exit_code": 0})
            self.assertTrue(c.initialization_required())
            with self.assertRaises(ValueError):
                c.initialize_from_model(response)
            c.initialize_backend("invalid or absent declaration")
            self.assertEqual(c.task_origin, "backend")
            self.assertFalse(c.initialization_required())
            self.assertEqual(set(c.outcomes), {"existing"})
            self.assertEqual(c.acceptance, [])
            self.assertFalse(c.verified)
            self.assertIn("backend_task_initialized", c.snapshot()["flags"])
            with self.assertRaises(ValueError):
                c.initialize_backend("duplicate")
            with self.assertRaises(ValueError):
                c.control("begin_task", {"objective": "Fix", "steps": plan(), "success_criteria": ["fixed"]})
            c.revised("Change requirement")
            self.assertFalse(c.initialization_required())
            self.assertTrue(c.plan_update_allowed)

    def test_weighted_routing_mixed_workload(self):
        sequences = [
            (["modification"] * 7, 7, 21),
            (["repo_inspect"] * 9, None, 12),
            (["inspection", "repo_inspect"] * 15, None, 15),
            (["modification", "repo_inspect", "modification", "inspection", "modification"], None, 14),
            (["modification", "repo_inspect", "modification", "inspection", "modification", "inspection", "repo_inspect"], None, 16),
            (["modification"] * 6 + ["repo_inspect"] * 2, 7, 23),
            (["verification"] * 10, 10, 20),
            (["verification", "repo_inspect"] * 4, None, 12),
        ]
        for intents, expected_trigger, expected_score in sequences:
            with self.subTest(intents=intents):
                c = AgentControl("Look into this")
                trigger = None
                for i, intent in enumerate(intents):
                    c.begin_round()
                    name = "repo_inspect" if intent == "repo_inspect" else "sandbox_exec"
                    command = {"modification": f"touch file{i}", "inspection": f"cat file{i}",
                               "verification": f"gcc file{i}.c", "repo_inspect": ""}[intent]
                    c.observe(name, str(i), {"command": command}, {"exit_code": 0, "stdout": f"result{i}"})
                    if c.initialization_required() and trigger is None:
                        trigger = i + 1
                self.assertEqual(trigger, expected_trigger)
                self.assertEqual(c.routing_snapshot()["score"], expected_score)
                if trigger:
                    self.assertIn("routing_score_threshold", c.flags)
                    self.assertEqual([x["function"]["name"] for x in c.initialization_tools()], ["begin_task"])
                else:
                    self.assertFalse(c.initialization_required())

    def test_research_volume_is_not_routing_evidence(self):
        c = AgentControl("Find information", thresholds=Thresholds(elapsed=0, generated=1))
        for i in range(30):
            c.begin_round()
            c.usage({"completion_tokens": 1000})
            c.end_round()
            name = "web_call" if i % 2 else "memory_call"
            c.observe(name, str(i), {"query": str(i)}, {"content": str(i)})
        self.assertEqual(c.calls, 30)
        self.assertEqual(c.routing_snapshot()["score"], 0)
        self.assertEqual(c.mode, "lightweight")
        self.assertFalse(c.initialization_required())
        self.assertTrue({"round_threshold", "tool_call_threshold", "elapsed_threshold",
                         "generated_token_threshold"} <= c.flags)
        self.assertNotIn("auto_escalated", c.flags)

    def test_weighted_routing_window_rejections_and_revision(self):
        c = AgentControl("Investigate", thresholds=Thresholds(routing_score=100, routing_window=3))
        c.observe("sandbox_exec", "1", {"command": "touch file"}, {"exit_code": 1})
        c.observe("repo_inspect", "2", {}, {"status": "not_executed"})
        c.observe("repo_inspect", "3", {}, {"exit_code": 0})
        self.assertEqual(c.routing_snapshot()["score"], 7)
        self.assertEqual(c.routing_snapshot()["mixed_bonus"], 3)
        c.observe("sandbox_exec", "4", {}, {"error": "invalid_arguments"})
        c.observe("sandbox_exec", "5", {}, {"cancelled": True})
        c.observe("sandbox_exec", "6", {}, {"approved": False})
        self.assertEqual(c.routing_snapshot()["score"], 7)
        for i in range(3):
            c.observe("web_call", f"web{i}", {}, {"content": str(i)})
        self.assertEqual(c.routing_snapshot()["score"], 0)
        self.assertEqual(c.routing_snapshot()["lifetime_base"], 4)
        self.assertEqual(c.routing_snapshot()["mixed_bonus"], 0)
        c.revised("New request")
        self.assertEqual(c.routing_snapshot()["score"], 0)

    def test_routine_smoke_test_does_not_enter_task_mode(self):
        from adaptive_routing.agent_control import TASK_TOOLS, obj_schema
        c = AgentControl("Try spawning agents to test app capabilities")
        self.assertTrue(c.simple_agent_probe())
        self.assertFalse(c.initialization_required())
        self.assertEqual(c.decision("high", 8192), {"reasoning_effort": "high", "thinking_budget_tokens": 2048})
        delegate = obj_schema("delegate_workers", "Delegate", {})
        names = {t["function"]["name"] for t in c.task_tools([*TASK_TOOLS, delegate])}
        self.assertNotIn("begin_task", names)
        self.assertIn("delegate_workers", names)
        with self.assertRaises(ValueError):
            c.control("begin_task", {"objective": "Smoke test", "steps": plan(), "success_criteria": ["worker works"]})
        for i in range(20):
            c.begin_round()
            c.observe("delegate_workers" if i % 2 else "delegate_worker", str(i),
                      {"assignment": str(i)}, {"status": "accepted", "id": str(i)})
        self.assertEqual(c.routing_snapshot()["score"], 0)
        self.assertEqual(c.mode, "lightweight")
        # A simple probe can still escalate if it turns into sustained real work.
        for i in range(7):
            c.observe("sandbox_exec", f"exec{i}", {"command": f"touch file{i}"}, {"exit_code": 0, "stdout": str(i)})
        self.assertTrue(c.initialization_required())
        self.assertEqual([t["function"]["name"] for t in c.task_tools(c.initialization_tools())], ["begin_task"])
        c.initialize_backend("Sustained execution")
        self.assertEqual(c.mode, "structured")

    def test_no_early_routing_for_small_changes_or_scattered_calls(self):
        for prompt in ("Fix a typo in the backend and output a patch.",
                       "Test the app, spawn workers and inspect their results.",
                       "Review the backend and suggest how to fix, update and redesign the implementation. "
                       "Please explain what changes would be appropriate and how the modules work together. " * 3):
            self.assertFalse(AgentControl(prompt).initialization_required())
        c = AgentControl("Investigate as needed")
        for i in range(30):
            name = "sandbox_exec" if i % 5 == 0 else "web_call"
            c.observe(name, str(i), {"query": str(i), "command": f"touch file{i}"}, {"stdout": str(i)})
        self.assertEqual(c.routing_snapshot()["lifetime_base"], 18)
        self.assertLess(c.routing_snapshot()["score"], 18)
        self.assertFalse(c.initialization_required())
        self.assertFalse(AgentControl("Spawn agents to implement a complex module").simple_agent_probe())

    def test_pinned_effort_and_adaptive_recovery_budget(self):
        c = AgentControl("Tell me more about this")
        c.begin_round()
        self.assertEqual(c.decision("xhigh", -1), {"reasoning_effort": "xhigh", "thinking_budget_tokens": 2048})
        self.assertEqual(c.decision("medium", 1024), {"reasoning_effort": "xhigh", "thinking_budget_tokens": 2048})
        c.begin_round()
        c.active_flags.add("repeated_observation")
        self.assertEqual(c.decision("xhigh", 8192), {"reasoning_effort": "xhigh", "thinking_budget_tokens": 3072})
        c.active_flags.add("stagnation")
        c.consecutive_failures = 3
        self.assertEqual(c.decision("medium", 1024), {"reasoning_effort": "xhigh", "thinking_budget_tokens": 3072})

    def test_worker_cannot_change_task_scope(self):
        c = AgentControl("Worker assignment", worker=True)
        with self.assertRaises(ValueError):
            c.control("begin_task", {"objective": "Different task"})
        with self.assertRaises(ValueError):
            c.control("read_task_observation", {"observation_id": "other"})


if __name__ == "__main__":
    unittest.main()
