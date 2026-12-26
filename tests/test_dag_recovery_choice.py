"""Runtime smoke tests for model-selected mandatory recovery and graph edges."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS
from adaptive_routing.dag_plan import DAGPlan, DAG_SCHEMA, build_dag


def node(ident, stage="implementation", importance="high", predecessors=()):
    return dict(id=ident, stage=stage, task=ident, complexity="high",
                importance=importance, predecessors=list(predecessors),
                flags=["backend_implementation" if stage == "implementation" else "delivery"])


def graph(importance="high"):
    return dict(stages=[
        dict(id="implementation", title="Implement", phase="implement", priority=0),
        dict(id="delivery", title="Deliver", phase="finalize", priority=3)],
        nodes=[node("a", importance=importance),
               node("b", predecessors=["a"]),
               node("deliver", "delivery", predecessors=["a", "b"])])


def children():
    return [dict(id="a1", task="Repair first part", flags=["backend_implementation"]),
            dict(id="a2", task="Repair second part", flags=["backend_implementation"])]


def start(c, raw):
    c.control("begin_task", dict(objective="Build feature", success_criteria=["done"], dag=raw))
    c.enforce_stage_limit()
    return c


def charge(c, count, prefix):
    stage = c.active_stage()["id"]
    calls = [dict(id=f"{prefix}{i}", function=dict(name="sandbox_exec",
             arguments=json.dumps(dict(stage_id=stage, summary="Stub", command="echo ok"))))
             for i in range(count)]
    c.charge_stage_calls(calls, {"sandbox_exec"})
    for call in calls:
        c.outcomes[call["id"]] = dict(failed=False, tool="sandbox_exec")
    return [call["id"] for call in calls]


def fail(c, prefix):
    n = c.active_dag_node()
    ids = charge(c, c.dag_node_available(n, c.active_stage()), prefix)
    c.outcomes[ids[-1]]["failed"] = True
    c.enforce_stage_limit()
    c.control("marked_current_stage_partial", {"stage_id": c.active_stage()["id"], "node_id": n.id,
                                               "summary": "Intentional stub failure"})


def finish(c, prefix):
    n = c.active_dag_node()
    ids = charge(c, 1, prefix)
    c.control("marked_current_stage_done", dict(stage_id=c.active_stage()["id"],
              node_id=n.id, summary="Success", evidence_ids=ids))


class RecoveryTests(unittest.TestCase):
    def test_high_retry_then_decompose_same_stage_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            c = start(AgentControl("Build feature", journal=Path(directory) / "task.json", context_id="chat"), graph())
            fail(c, "initial")
            n = c.pending_recovery()
            self.assertEqual(n.id, "a")
            self.assertEqual(set(c.dag.recovery_options(n.id)), {"retry", "decompose"})
            self.assertEqual(c.dag.ready(), [])
            self.assertEqual({t["function"]["name"] for t in c.task_tools(TASK_TOOLS)},
                             {"retry_node", "decompose_node", "stop_task", "cancel_task"})
            with self.assertRaisesRegex(ValueError, "Mandatory DAG recovery"):
                c.advance_stage("forced_partial", "bypass")
            with self.assertRaisesRegex(ValueError, "unknown arguments.*bad"):
                c.control("retry_node", {"node_id": "a", "bad": 1})
            used = c.active_stage()["calls"]
            b_budget = c.dag.node("b").tool_budget
            c.control("retry_node", {"node_id": "a", "stage_id": "implementation", "summary": "localized repair"})
            self.assertEqual(c.active_dag_node().id, "a")
            fail(c, "retry")
            self.assertEqual(c.active_stage()["calls"], used)
            self.assertGreater(c.active_stage()["retry_calls"], 0)
            c.control("decompose_node", {"node_id": "a", "stage_id": "implementation", "summary": "split", "children": children()})
            self.assertEqual(c.active_stage()["id"], "decomposition")
            self.assertEqual(c.active_dag_node().id, "a1")
            self.assertEqual(set(c.dag.node("b").predecessors), {"a1", "a2"})
            self.assertEqual(set(c.dag.node("deliver").predecessors), {"a1", "a2", "b"})
            self.assertEqual(c.dag.node("a").status, "decomposed")
            self.assertEqual(c.dag.node("b").tool_budget, b_budget)
            self.assertNotIn("b", [n.id for n in c.dag.ready()])
            finish(c, "child1")
            self.assertEqual(c.active_dag_node().id, "a2")
            c.control("stop_task", {"reason": "pause recovery"})
            restored = AgentControl("Build feature", journal=Path(directory) / "resume.json", context_id="chat")
            restored.control("resume_task", {})
            self.assertEqual(restored.active_stage()["id"], "decomposition")
            self.assertEqual(restored.active_dag_node().id, "a2")
            finish(restored, "child2")
            restored.enforce_stage_limit()
            self.assertEqual(restored.active_stage()["id"], "implementation")
            self.assertEqual(restored.active_dag_node().id, "b")
            self.assertEqual(restored.active_stage()["calls"], used)
            self.assertEqual(restored.dag.stage_used["decomposition"], 2)
            finish(restored, "sibling")
            restored.enforce_stage_limit()
            self.assertEqual(restored.active_dag_node().id, "deliver")
            finish(restored, "delivery")
            self.assertEqual(restored.task_status, "completed")
            self.assertEqual(restored.dag.used_tools, sum(restored.dag.stage_used.values()) + restored.dag.retry_used)

    def test_medium_can_decompose_without_retry(self):
        c = start(AgentControl("Build feature"), graph("medium"))
        fail(c, "medium")
        self.assertEqual(set(c.dag.recovery_options("a")), {"retry", "decompose"})
        c.control("decompose_node", {"node_id": "a", "children": children()})
        self.assertEqual(c.dag.retry_remaining(), 25)
        self.assertTrue(c.dag.decomposition_used)
        self.assertEqual(c.dag.node("a").retries, 0)
        fail(c, "childfail")
        self.assertEqual(set(c.dag.recovery_options("a1")), {"retry"})
        with self.assertRaisesRegex(ValueError, "unavailable"):
            c.control("decompose_node", {"node_id": "a1", "children": children()})
        # Exhaust two permitted retries; mandatory recovery cannot advance.
        # Retrying a child must not charge the decomposition stage again.
        initial_decomposition_used = c.dag.stage_used["decomposition"]
        for i in range(2):
            c.control("retry_node", {"node_id": "a1"})
            fail(c, f"childretry{i}")
            self.assertEqual(c.dag.stage_used["decomposition"], initial_decomposition_used)
        recovery_stage = next(s for s in c.task_state()["stages"] if s["id"] == "decomposition")
        self.assertEqual(recovery_stage["calls"], initial_decomposition_used)
        self.assertEqual(recovery_stage["retry_calls"], c.dag.retry_used)
        self.assertEqual(c.task_status, "paused")
        self.assertEqual(c.dag.node("b").status, "pending")
        self.assertEqual(c.dag.node("a1").retries, 2)

    def test_retry_pool_exhausted_only_decompose_available(self):
        p = build_dag([node("a"), node("b"), node("c", importance="low")])
        def attempt(ident, done=False):
            p.start(ident)
            p.charge(ident, p.available(ident))
            p.finish(ident, "completed" if done else "partial")
        attempt("a")
        p.retry("a")
        attempt("a")
        p.retry("a")
        attempt("a", done=True)
        attempt("b")
        p.retry("b")
        attempt("b")
        self.assertEqual(p.retry_remaining(), 0)
        self.assertEqual(p.recover_partial("b")["options"], {"decompose": 20})
        p.decompose("b", children())
        self.assertEqual(p.retry_remaining(), 0)
        self.assertEqual(p.stage_used["implementation"], 24)
        self.assertTrue(all(n.stage == "decomposition" for n in p.ready()))

    def test_edges_required_and_preserved(self):
        raw = graph()
        p = build_dag(raw)
        self.assertEqual(p.to_dict()["edges"], [
            {"from": "a", "to": "b"}, {"from": "a", "to": "deliver"}, {"from": "b", "to": "deliver"}])
        self.assertEqual(DAGPlan.from_dict(p.to_dict()).to_dict()["edges"], p.to_dict()["edges"])
        damaged = p.to_dict()
        damaged["edges"] = []
        with self.assertRaisesRegex(ValueError, "Persisted explicit edges"):
            DAGPlan.from_dict(damaged)
        self.assertIn("predecessors", DAG_SCHEMA["properties"]["nodes"]["items"]["required"])
        del raw["nodes"][1]["predecessors"]
        with self.assertRaisesRegex(ValueError, "explicitly declare predecessors"):
            build_dag(raw)

    def test_decomposition_inherits_same_stage_prerequisites_and_rejects_bad_children(self):
        p = build_dag([node("root"), node("a", predecessors=["root"]),
                       node("b", predecessors=["a"])])
        p.start("root")
        p.finish("root")
        p.start("a")
        p.finish("a", "partial")
        p.recover_partial("a")
        before = p.to_dict()
        with self.assertRaisesRegex(ValueError, "Duplicate child"):
            p.decompose("a", [children()[0], children()[0]])
        self.assertEqual(p.to_dict(), before)
        p.decompose("a", children())
        self.assertEqual(p.node("a1").predecessors, ["root"])
        self.assertEqual(p.node("a2").predecessors, ["root"])
        self.assertEqual(set(p.node("root").successors), {"a", "a1", "a2"})
        self.assertEqual([n.id for n in p.ready()], ["a1", "a2"])
        p.start("a1")
        p.finish("a1")
        self.assertEqual([n.id for n in p.ready()], ["a2"])
        p.start("a2")
        p.finish("a2")
        self.assertEqual([n.id for n in p.ready()], ["b"])

    def test_low_partial_still_advances(self):
        c = start(AgentControl("Build feature"), graph("low"))
        fail(c, "low")
        self.assertEqual(c.dag.node("a").result["decision"], "advance")
        self.assertEqual(c.active_dag_node().id, "b")
        self.assertEqual(c.dag.retry_remaining(), 25)


if __name__ == "__main__":
    unittest.main()
