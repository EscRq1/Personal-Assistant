"""Round-by-round controller smoke tests (no live inference or Docker required)."""
import json
import tempfile
import unittest
from pathlib import Path

from test_completion_validation import completion, reject_completion, sequential, stage
from test_dag_recovery_choice import graph, start as start_dag, children
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS, Thresholds, obj_schema

TOOLS = [obj_schema("sandbox_exec", "Run command", {"command": {"type": "string"}}, ("command",)), *TASK_TOOLS]
VALIDATION = {"marked_current_stage_done", "marked_current_stage_partial", "stop_task", "cancel_task"}


def admitted(c):
    return {t["function"]["name"] for t in c.task_tools(TOOLS)}


def run(c, ident, exit_code=0, *, command=None, allow_convergence=True):
    """Simulate real main loop: admission, execution receipt, next-round gate."""
    c.begin_round()
    args = dict(stage_id=c.active_stage()["id"], summary="Stub execution",
                command=command or f"echo {ident}")
    c.charge_stage_calls([dict(id=ident, function=dict(name="sandbox_exec",
                        arguments=json.dumps(args)))], admitted(c))
    c.observe("sandbox_exec", ident, args, dict(exit_code=exit_code))
    c.end_round()
    c.enforce_stage_limit(allow_convergence=allow_convergence)
    return ident


def partial(c):
    args = dict(stage_id=c.active_stage()["id"], summary="Unfinished")
    if c.dag is not None:
        args["node_id"] = c.active_dag_node().id
    return c.control("marked_current_stage_partial", args)


class ConvergenceCoordinationTests(unittest.TestCase):
    def test_high_and_medium_recovery_and_fresh_retry_scope(self):
        for importance in ("high", "medium"):
            with self.subTest(importance=importance):
                c = start_dag(AgentControl("Build feature"), graph(importance))
                catalog = json.dumps(c.prompt_tools(TOOLS))
                sibling = c.dag.node("b").tool_budget
                for i in range(5):
                    run(c, f"failed{i}", 1)
                    self.assertFalse(c.should_stop())
                    if i == 1:
                        self.assertIn("consecutive_failures", c.notice())
                    if i == 2:
                        self.assertIn("3 consecutive failures", c.notice())
                    if i < 4:
                        self.assertIsNone(c.completion_window())
                self.assertEqual(c.task_status, "active")
                self.assertEqual(c.task_state()["completion_validation"]["reason"], "convergence")
                self.assertEqual(admitted(c), VALIDATION)
                with self.assertRaises(ValueError):
                    run(c, "extra")
                self.assertEqual(c.dag.used_tools, 5)
                partial(c)
                self.assertEqual(c.pending_recovery().id, "a")
                self.assertEqual(set(c.dag.recovery_options("a")), {"retry", "decompose"})
                c.control("retry_node", {"node_id": "a"})
                self.assertEqual(c.consecutive_failures, 0)
                self.assertNotIn("planned_convergence", c.active_flags)
                self.assertIsNone(c.completion_window())
                self.assertFalse(c.dag.decomposition_used)
                # Consecutive failures in retry must be scoped to this attempt.
                for i in range(5):
                    run(c, f"retry{i}", 1)
                    if i < 4:
                        self.assertIsNone(c.completion_window())
                self.assertEqual(c.dag.retry_used, 5)
                self.assertEqual(c.active_stage()["calls"], 5)
                self.assertEqual(c.active_stage()["retry_calls"], 5)
                partial(c)
                c.control("decompose_node", {"node_id": "a", "children": children()})
                self.assertEqual(c.active_dag_node().id, "a1")
                self.assertEqual(c.consecutive_failures, 0)
                self.assertIsNone(c.completion_window())
                for child in ("a1", "a2"):
                    self.assertEqual(c.active_dag_node().id, child)
                    ident = run(c, child)
                    completion(c, [ident], node_id=child)
                c.enforce_stage_limit()
                self.assertEqual(c.active_dag_node().id, "b")
                self.assertEqual(c.dag.node("b").tool_budget, sibling)
                self.assertEqual(c.active_stage()["calls"], 5)
                completion(c, [run(c, "sibling")], node_id="b")
                c.enforce_stage_limit()
                completion(c, [run(c, "delivery")], node_id="deliver")
                self.assertEqual(c.task_status, "completed")
                self.assertEqual(c.dag.used_tools, 14)
                self.assertEqual(c.dag.used_tools, sum(c.dag.stage_used.values()) + c.dag.retry_used)
                self.assertEqual(json.dumps(c.prompt_tools(TOOLS)), catalog)

    def test_low_importance_convergence_advances_only_that_node(self):
        c = start_dag(AgentControl("Build feature"), graph("low"))
        for i in range(5):
            run(c, f"bad{i}", 1)
        self.assertEqual(c.task_state()["completion_validation"]["reason"], "convergence")
        partial(c)
        self.assertEqual(c.dag.node("a").status, "partial")
        self.assertEqual(c.dag.node("a").result["decision"], "advance")
        self.assertEqual(c.active_dag_node().id, "b")
        self.assertEqual(c.dag.retry_remaining(), 25)
        self.assertFalse(c.dag.decomposition_used)
        self.assertFalse(c.should_stop())

    def test_sequential_full_four_stage_smoke(self):
        c = AgentControl("Build feature")
        c.control("begin_task", dict(objective="Build", success_criteria=["deliver"],
            steps=[stage("inspect", "explore", 3), stage("implement", "implement", 3),
                   stage("verify", "verify", 2), stage("deliver", "finalize", 3)]))
        catalog = json.dumps(c.prompt_tools(TOOLS))
        for name, count in (("inspect", 5), ("implement", 5), ("verify", 10), ("deliver", 5)):
            self.assertEqual(c.active_stage()["id"], name)
            for i in range(count):
                ident = run(c, f"{name}{i}", int(name == "verify" and i == count-1))
                self.assertFalse(c.should_stop())
                if i < count-1:
                    self.assertIsNone(c.completion_window())
            self.assertEqual(c.task_state()["completion_validation"]["reason"], "quota_exhausted")
            self.assertEqual(admitted(c), VALIDATION)
            if name == "implement":
                reject_completion(c, [])
                c.enforce_stage_limit()
                reject_completion(c, ["fake"])
                c.enforce_stage_limit()
                self.assertEqual(c.task_state()["completion_validation"]["remaining_attempts"], 1)
            if name == "verify":
                reject_completion(c, [ident])
                c.enforce_stage_limit()
                partial(c)
            else:
                completion(c, [ident])
            self.assertEqual(json.dumps(c.prompt_tools(TOOLS)), catalog)
        self.assertEqual([s["status"] for s in c.stages], ["done", "done", "forced_partial", "done"])
        self.assertEqual(sum(s["calls"] for s in c.stages), 25)
        self.assertIsNone(c.dag)
        self.assertEqual(c.task_status, "partial")

    def test_sequential_early_convergence_persisted_and_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c = sequential(journal=root/"first.json", context_id="chat")
            for i in range(5):
                run(c, f"failed{i}", 1)
            self.assertEqual(c.active_stage()["calls"], 5)
            self.assertEqual(admitted(c), VALIDATION)
            reject_completion(c, ["failed4"])
            c.enforce_stage_limit()
            c.control("stop_task", {"reason": "pause validation"})
            r = AgentControl("Resume", journal=root/"second.json", context_id="chat")
            r.control("resume_task", {})
            self.assertEqual(r.task_state()["completion_validation"]["reason"], "convergence")
            self.assertEqual(r.task_state()["completion_validation"]["remaining_attempts"], 2)
            self.assertEqual(admitted(r), VALIDATION)
            for _ in range(2):
                reject_completion(r, [])
                r.enforce_stage_limit()
            self.assertEqual(r.stages[0]["status"], "forced_partial")
            self.assertEqual(r.stages[0]["calls"], 5)
            self.assertEqual(r.active_stage()["id"], "deliver")
            self.assertEqual(r.consecutive_failures, 0)
            completion(r, [run(r, "delivery")])
            self.assertEqual(r.task_status, "partial")

    def test_repeated_success_can_still_complete_with_evidence(self):
        c = sequential(thresholds=Thresholds(stop_no_progress=3))
        for i in range(4):
            ident = run(c, f"repeat{i}", command="echo same")
        self.assertEqual(c.task_state()["completion_validation"]["reason"], "convergence")
        self.assertEqual(c.active_stage()["calls"], 4)
        completion(c, [ident])
        self.assertEqual(c.stages[0]["status"], "done")
        self.assertNotIn("repeated_observation", c.active_flags)
        self.assertEqual(c.active_stage()["id"], "deliver")

    def test_active_swarm_defers_only_convergence_not_stage_caps(self):
        c = sequential()
        for i in range(5):
            run(c, f"bad{i}", 1, allow_convergence=False)
        self.assertIsNone(c.completion_window())
        self.assertFalse(c.should_stop())
        c.enforce_stage_limit(allow_convergence=True)
        self.assertEqual(c.task_state()["completion_validation"]["reason"], "convergence")
        c = sequential()
        for i in range(10):
            run(c, f"bad{i}", 1, allow_convergence=False)
        self.assertEqual(c.task_state()["completion_validation"]["reason"], "quota_exhausted")

    def test_ordinary_and_worker_stops_unchanged(self):
        for worker in (False, True):
            c = AgentControl("Work", worker=worker, thresholds=Thresholds(stop_no_progress=5))
            for i in range(5):
                c.begin_round()
                c.observe("sandbox_exec", str(i), {"command": "false"}, {"exit_code": 1})
            self.assertTrue(c.should_stop())
        c = AgentControl("Work", routing_enabled=False, thresholds=Thresholds(stop_no_progress=5))
        for i in range(5):
            c.begin_round()
            c.observe("sandbox_exec", str(i), {"command": "false"}, {"exit_code": 1})
        self.assertFalse(c.should_stop())


if __name__ == "__main__":
    unittest.main()
