"""Exact cap, bounded completion submissions, evidence, and stable tool catalog."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS, obj_schema
from test_dag_recovery_choice import graph, start as start_dag

def stage(ident, phase, priority):
    return dict(id=ident, title=ident, phase=phase, priority=priority)

def sequential(**kwargs):
    c = AgentControl("Build a feature", **kwargs)
    c.control("begin_task", dict(objective="Build feature", success_criteria=["done"],
        steps=[stage("verify", "verify", 2), stage("deliver", "finalize", 3)]))
    return c

def charge(c, count, prefix, outcome=None):
    ids = []
    for i in range(count):
        ident = f"{prefix}{i}"
        args = dict(stage_id=c.active_stage()["id"], summary="Test", command="echo ok")
        c.charge_stage_calls([dict(id=ident, function=dict(name="sandbox_exec", arguments=json.dumps(args)))], {"sandbox_exec"})
        c.observe("sandbox_exec", ident, args, outcome if outcome is not None else {"exit_code": 0})
        ids.append(ident)
    return ids

def completion(c, ids, **extra):
    args = dict(stage_id=c.active_stage()["id"], summary="finished", evidence_ids=ids, **extra)
    return c.control("marked_current_stage_done", args)

def reject_completion(c, ids, **extra):
    try:
        completion(c, ids, **extra)
    except ValueError as exc:
        c.reject_stage_attempt(str(exc))
        return str(exc)
    raise AssertionError("Invalid completion accepted")

class CompletionValidationTests(unittest.TestCase):
    def test_sequential_exact_cap_and_two_invalid_submissions(self):
        c = sequential()
        tools = [obj_schema("sandbox_exec", "Run", {"command": {"type": "string"}}, ("command",)), *TASK_TOOLS]
        catalog = json.dumps(c.prompt_tools(tools))
        ids = charge(c, 10, "test")
        self.assertIsNone(c.enforce_stage_limit())
        for _ in range(5):
            self.assertIsNone(c.enforce_stage_limit())  # No inference rejects, no attempt lost.
        self.assertEqual(c.active_stage()["id"], "verify")
        self.assertEqual({t["function"]["name"] for t in c.task_tools(tools)},
                         {"marked_current_stage_done", "marked_current_stage_partial", "stop_task", "cancel_task"})
        self.assertEqual(json.dumps(c.prompt_tools(tools)), catalog)
        with self.assertRaises(ValueError):
            charge(c, 1, "extra")
        self.assertIn("eligible IDs", reject_completion(c, []))
        self.assertIsNone(c.enforce_stage_limit())
        self.assertIn("evidence", reject_completion(c, ["fabricated"]))
        self.assertIsNone(c.enforce_stage_limit())
        self.assertEqual(c.task_state()["completion_validation"]["remaining_attempts"], 1)
        completion(c, ids[-1:])
        self.assertEqual(c.stages[0]["status"], "done")
        self.assertEqual(c.stages[0]["calls"], 10)
        self.assertEqual(c.stages[0]["completion_verification"]["status"], "receipts_verified")
        self.assertEqual(json.dumps(c.prompt_tools(tools)), catalog)

    def test_sequential_three_invalid_submissions_force_partial(self):
        c = sequential()
        charge(c, 10, "test")
        c.enforce_stage_limit()
        for i in range(3):
            reject_completion(c, [])
            result = c.enforce_stage_limit()
            if i < 2:
                self.assertIsNone(result)
        self.assertEqual(c.stages[0]["status"], "forced_partial")
        self.assertEqual(c.active_stage()["id"], "deliver")

    def test_evidence_scope_and_denied_cancelled_rejected_failed(self):
        for outcome in ({"exit_code": 1}, {"cancelled": True}, {"status": "not_executed"},
                        {"approved": False}, {"error": "invalid_arguments"}):
            with self.subTest(outcome=outcome):
                c = sequential()
                ids = charge(c, 1, "bad", outcome)
                with self.assertRaisesRegex(ValueError, "evidence"):
                    completion(c, ids)
                c.control("marked_current_stage_partial", {"stage_id": "verify", "summary": "failed"})
                self.assertEqual(c.stages[0]["status"], "forced_partial")
        c = sequential()
        ids = charge(c, 1, "good")
        c.observe("sandbox_exec", "other", {}, {"exit_code": 0})
        with self.assertRaises(ValueError):
            completion(c, ["other"])
        completion(c, ids)
        with self.assertRaises(ValueError):
            completion(c, ids)

    def test_dag_final_retry_success_survives_bad_submission(self):
        c = start_dag(AgentControl("Build feature"), graph())
        for attempt in range(2):
            n = c.active_dag_node()
            charge(c, c.dag_node_available(n, c.active_stage()), f"fail{attempt}", {"exit_code": 1})
            c.enforce_stage_limit()
            c.control("marked_current_stage_partial", dict(stage_id="implementation", node_id="a", summary="failed"))
            c.control("retry_node", {"node_id": "a"})
        n = c.active_dag_node()
        ids = charge(c, c.dag_node_available(n, c.active_stage()), "last")
        c.enforce_stage_limit()
        before = c.dag.used_tools
        reject_completion(c, [], node_id="a")
        c.enforce_stage_limit()
        reject_completion(c, ["fail00"], node_id="a")
        c.enforce_stage_limit()
        self.assertFalse(c.dag.decomposition_used)
        completion(c, ids[-1:], node_id="a")
        self.assertEqual(c.dag.node("a").status, "completed")
        self.assertEqual(c.dag.used_tools, before)
        self.assertFalse(c.dag.decomposition_used)
        self.assertEqual(c.active_dag_node().id, "b")

    def test_dag_three_rejected_submissions_trigger_recovery_only_once(self):
        c = start_dag(AgentControl("Build feature"), graph())
        node = c.active_dag_node()
        charge(c, c.dag_node_available(node, c.active_stage()), "initial")
        c.enforce_stage_limit()
        before = c.dag.used_tools
        for i in range(3):
            reject_completion(c, [], node_id="a")
            c.enforce_stage_limit()
            if i < 2:
                self.assertEqual(c.active_dag_node().id, "a")
                self.assertIsNone(c.pending_recovery())
        self.assertEqual(c.pending_recovery().id, "a")
        self.assertEqual(set(c.dag.recovery_options("a")), {"retry", "decompose"})
        self.assertEqual(c.dag.used_tools, before)
        self.assertEqual(c.dag.retry_remaining(), 25)
        self.assertFalse(c.dag.decomposition_used)
        c.control("retry_node", {"node_id": "a"})
        self.assertNotIn("completion_rejections", c.active_dag_node().result)

    def test_resume_completion_window_preserves_receipts_and_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c = sequential(journal=root/"first.json", context_id="chat")
            ids = charge(c, 10, "test")
            c.enforce_stage_limit()
            reject_completion(c, [])
            # More recent observations cannot evict the admitted receipts.
            for i in range(70):
                c.observe("task_checkpoint", f"meta{i}", {}, {"status": "ok"})
            c.control("stop_task", {"reason": "pause"})
            r = AgentControl("Resume", journal=root/"second.json", context_id="chat")
            r.control("resume_task", {})
            self.assertEqual(r.task_state()["completion_validation"]["remaining_attempts"], 2)
            completion(r, ids[-1:])
            self.assertEqual(r.stages[0]["status"], "done")
            self.assertEqual(r.stages[0]["calls"], 10)

if __name__ == "__main__":
    unittest.main()
