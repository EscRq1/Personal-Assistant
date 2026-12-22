import json
import sys
import tempfile
import unittest
from pathlib import Path
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from agent_control import AgentControl, EFFORTS, LEVELS, Thresholds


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
            self.assertTrue(selected == "none" or EFFORTS.index(selected) <= EFFORTS.index(effort))
            self.assertTrue(cap == -1 or 0 <= budget <= cap)
            self.assertEqual(c.decision(effort, cap, enabled=False)["thinking_budget_tokens"], 0)
        c = AgentControl("hello")
        c.begin_round()
        self.assertEqual(c.decision("high", 8192)["thinking_budget_tokens"], 256)
        c = AgentControl("Prove a nontrivial theorem")
        c.begin_round()
        self.assertEqual(c.decision("high", 8192)["thinking_budget_tokens"], 8192)
        self.assertEqual(c.mode, "direct")

    def test_runtime_escalation_and_convergence(self):
        c = AgentControl("Fix tests", thresholds=Thresholds(rounds=99, calls=3, no_progress=3, stop_no_progress=5))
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
            c.control("begin_task", {"objective": "Build", "steps": ["write", "test"],
                                     "success_criteria": ["works"],
                                     "acceptance": [{"type": "command", "command": "pytest"}]})
            c.begin_round()
            c.observe("sandbox_exec", "test1", {}, {"exit_code": 0})
            c.control("complete_task", {"status": "completed", "summary": "done", "evidence_ids": ["test1"]})
            self.assertFalse(c.verified)
            self.assertFalse(c.apply_verification([{"status": "failed"}])["passed"])
            self.assertIsNone(c.completion)
            self.assertIn("acceptance_failed", c.flags)
            c.control("complete_task", {"status": "completed", "summary": "repaired"})
            self.assertTrue(c.apply_verification([{"status": "passed"}])["passed"])
            self.assertTrue(c.completion["acceptance_checks_passed"])
            self.assertFalse(c.completion["criteria_verified"])
            saved = json.loads(journal.read_text())
            self.assertEqual(saved["context_id"], "chat")
            self.assertTrue(saved["verified"])
            c.revised("Different requirement")
            self.assertFalse(c.verified)
            self.assertFalse(c.criteria)
            self.assertIsNone(c.completion)
            self.assertEqual(json.loads(journal.read_text())["revision"], 1)

    def test_projection_sticky_pairing_and_exact_observation(self):
        c = AgentControl("Read repository", thresholds=Thresholds(context_tokens=1500, preserve_recent=2))
        raw = "header\n" + "long output\n" * 400 + "tail"
        messages = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "request"},
            {"role": "assistant", "tool_calls": [{"id": "old", "function": {"name": "sandbox_exec"}}]},
            {"role": "tool", "tool_call_id": "old", "content": raw},
            {"role": "assistant", "content": "next"},
            {"role": "user", "content": "more"}]
        view = c.prepare(messages)
        self.assertEqual(view[2], messages[2])
        self.assertEqual(view[3]["tool_call_id"], "old")
        self.assertIn("archived_observation", view[3]["content"])
        self.assertEqual(messages[3]["content"], raw)
        self.assertEqual(c.read_observation("old")["content"], raw)
        self.assertEqual(c.prepare(messages), view)
        self.assertEqual(c.compactions, 1)
        self.assertGreaterEqual(c.prefix_chars, len(messages))
        with self.assertRaises(ValueError):
            c.read_observation("other")

    def test_usage_and_notice_dedup(self):
        c = AgentControl("Fix", thresholds=Thresholds(generated=20, calls=1, routing_score=3))
        c.begin_round()
        c.usage({"completion_tokens": 23, "prompt_tokens": 110, "prompt_tokens_details": {"cached_tokens": 100}})
        c.end_round()
        c.observe("sandbox_exec", "1", {}, {"exit_code": 0})
        self.assertEqual(c.generated, 23)
        self.assertEqual(c.cached_tokens, 100)
        self.assertIn("generated_token_threshold", c.flags)
        self.assertIn("auto_escalated", c.notice())
        self.assertIsNone(c.notice())

    def test_explicit_same_context_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = AgentControl("Old", journal=root/"old.json", context_id="chat-a")
            old.control("begin_task", {"objective": "Old", "steps": ["implement", "test"], "acceptance": [{"type": "command", "command": "pytest"}]})
            old.control("update_task", {"findings": ["API exists"], "completed_steps": ["implement"]})
            newer = AgentControl("Continue", journal=root/"new.json", context_id="chat-a")
            result = newer.control("begin_task", {"objective": "Continue", "resume_latest": True})
            self.assertEqual(result["resumed_from"], old.id)
            self.assertEqual(result["findings"], ["API exists"])
            self.assertFalse(newer.verified)
            self.assertFalse(newer.outcomes)
            outsider = AgentControl("Continue", journal=root/"other.json", context_id="chat-b")
            with self.assertRaises(ValueError):
                outsider.control("begin_task", {"objective": "Continue", "resume_latest": True})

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
            c.observe("sandbox_exec", calls[0]["id"], {"command": f"echo {i}"}, {"exit_code": 0, "stdout": str(i)})
        self.assertEqual(c.calls, 8)
        self.assertTrue(c.initialization_required())
        self.assertIn("tool_call_threshold", c.flags)
        self.assertEqual([schema["function"]["name"] for schema in c.initialization_tools()], ["begin_task"])
        self.assertFalse(c.task_declared)
        with self.assertRaises(ValueError):
            c.control("complete_task", {"status": "completed", "summary": "done"})
        call = {"id": "plan", "function": {"name": "begin_task",
                "arguments": json.dumps({"objective": "Help", "steps": ["finish remaining work"],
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
            c.observe("sandbox_exec", "existing", {"command": "ls"}, {"exit_code": 0})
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
            c.control("begin_task", {"objective": "Fix", "steps": ["finish"], "success_criteria": ["fixed"]})
            self.assertEqual(c.task_origin, "model")
            self.assertFalse(c.initialization_required())
            with self.assertRaises(ValueError):
                c.control("begin_task", {"objective": "Duplicate"})
            c.revised("Change requirement")
            self.assertTrue(c.initialization_required())

    def test_weighted_routing_mixed_workload(self):
        sequences = [
            (["sandbox_exec"] * 4, 4, 12),
            (["repo_inspect"] * 6, 6, 12),
            (["sandbox_exec", "repo_inspect", "sandbox_exec"], 3, 14),
            (["repo_inspect", "sandbox_exec", "repo_inspect"], 3, 13),
            (["sandbox_exec"] * 6 + ["repo_inspect"] * 2, 4, 28),
        ]
        for names, expected_trigger, expected_score in sequences:
            with self.subTest(names=names):
                c = AgentControl("Look into this")
                trigger = None
                for i, name in enumerate(names):
                    c.begin_round()
                    c.observe(name, str(i), {"path": f"file{i}"}, {"exit_code": 0, "stdout": f"result{i}"})
                    if c.initialization_required() and trigger is None:
                        trigger = i + 1
                self.assertEqual(trigger, expected_trigger)
                self.assertEqual(c.routing_snapshot()["score"], expected_score)
                self.assertIn("routing_score_threshold", c.flags)
                self.assertEqual([x["function"]["name"] for x in c.initialization_tools()], ["begin_task"])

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
        c.observe("sandbox_exec", "1", {}, {"exit_code": 1})
        c.observe("repo_inspect", "2", {}, {"status": "not_executed"})
        c.observe("repo_inspect", "3", {}, {"exit_code": 0})
        self.assertEqual(c.routing_snapshot()["score"], 11)
        self.assertEqual(c.routing_snapshot()["mixed_bonus"], 6)
        c.observe("sandbox_exec", "4", {}, {"error": "invalid_arguments"})
        c.observe("sandbox_exec", "5", {}, {"cancelled": True})
        c.observe("sandbox_exec", "6", {}, {"approved": False})
        self.assertEqual(c.routing_snapshot()["score"], 11)
        for i in range(3):
            c.observe("web_call", f"web{i}", {}, {"content": str(i)})
        self.assertEqual(c.routing_snapshot()["score"], 5)
        self.assertEqual(c.routing_snapshot()["mixed_bonus"], 0)
        c.revised("New request")
        self.assertEqual(c.routing_snapshot()["score"], 0)

    def test_worker_cannot_change_task_scope(self):
        c = AgentControl("Worker assignment", worker=True)
        with self.assertRaises(ValueError):
            c.control("begin_task", {"objective": "Different task"})
        with self.assertRaises(ValueError):
            c.control("read_task_observation", {"observation_id": "other"})


if __name__ == "__main__":
    unittest.main()
