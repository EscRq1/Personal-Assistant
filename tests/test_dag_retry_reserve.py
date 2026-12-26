"""Regression tests for independent DAG retry accounting and runtime admission."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl
from adaptive_routing.dag_plan import DAGPlan, build_dag
from adaptive_routing.task_plan import GLOBAL_TOOL_BUDGET


def node(ident, importance="medium", stage="implementation", predecessors=()):
    return dict(id=ident, stage=stage, task=ident, flags=[
        "backend_implementation" if stage == "implementation" else "delivery"],
        complexity="high", importance=importance, predecessors=list(predecessors))


def graph():
    return dict(stages=[
        dict(id="implementation", title="Implement", phase="implement", priority=1),
        dict(id="delivery", title="Deliver", phase="finalize", priority=3)],
        nodes=[node("a"), node("b"), node("deliver", stage="delivery", predecessors=["a", "b"])])


def exhaust(plan, ident):
    plan.start(ident)
    plan.charge(ident, plan.available(ident))
    plan.finish(ident, "partial")


class RetryReserveTests(unittest.TestCase):
    def test_retry_does_not_starve_sibling_and_survives_decomposition(self):
        p = build_dag(graph())
        self.assertEqual(p.global_tool_budget, 145)
        self.assertEqual(p.retry_remaining(), 25)
        b_budget = p.node("b").tool_budget
        exhaust(p, "a")
        ordinary = p.stage_used["implementation"]
        p.retry("a")
        exhaust(p, "a")
        self.assertEqual(p.stage_used["implementation"], ordinary)
        self.assertEqual(p.node("a").result["retry_used"], 7)
        p.retry("a")
        exhaust(p, "a")
        self.assertEqual(p.retry_used, 12)
        self.assertEqual(p.available("b"), b_budget)
        p = DAGPlan.from_dict(p.to_dict())
        self.assertEqual(p.retry_remaining(), 13)
        self.assertEqual(p.available("b"), b_budget)
        self.assertEqual(p.ready(), [])  # Cannot bypass mandatory recovery.
        children = p.decompose("a", [node("a_child")])
        child = children[0]
        p.start(child.id)
        p.charge(child.id, 2)
        self.assertEqual(p.stage_used["decomposition"], 2)
        self.assertEqual(p.retry_used, 12)
        p.finish(child.id, "partial")
        p.retry(child.id)
        p.start(child.id)
        p.charge(child.id, 1)
        self.assertEqual(p.stage_used["decomposition"], 2)
        self.assertEqual(p.retry_used, 13)
        p.finish(child.id)
        p.start("b")
        p.charge("b", b_budget)
        p.finish("b")
        self.assertEqual(DAGPlan.from_dict(p.to_dict()).to_dict(), p.to_dict())

    def test_global_retry_reserve_clamps_and_rejects_atomically(self):
        p = build_dag([node("a", "high"), node("b", "high"), node("c", "low")])
        exhaust(p, "a")
        p.retry("a")
        exhaust(p, "a")
        p.retry("a")
        p.start("a")
        p.charge("a", p.available("a"))
        p.finish("a")
        exhaust(p, "b")
        p.retry("b")
        self.assertEqual(p.node("b").tool_budget, 7)
        p.start("b")
        before = p.to_dict()
        with self.assertRaises(ValueError):
            p.charge("b", 8)
        self.assertEqual(p.to_dict(), before)
        p.charge("b", 7)
        p.finish("b", "partial")
        self.assertEqual(p.retry_remaining(), 0)
        with self.assertRaisesRegex(ValueError, "Insufficient budget"):
            p.retry("b")
        self.assertGreater(p.available("c"), 0)
        self.assertEqual(p.used_tools, sum(p.stage_used.values()) + 25)

    def test_old_checkpoint_keeps_existing_cap_and_usage(self):
        p = build_dag([node("a")], global_tool_budget=100)
        exhaust(p, "a")
        old = p.to_dict()
        for key in ("retry_budget", "retry_used", "retry_remaining", "stage_retry_used"):
            old.pop(key)
        restored = DAGPlan.from_dict(old)
        self.assertEqual(restored.global_tool_budget, 100)
        self.assertEqual(restored.retry_budget, 0)
        self.assertEqual(restored.used_tools, p.used_tools)

    def test_runtime_retry_at_full_stage_cap_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "task.json"
            c = AgentControl("Build features", journal=journal, context_id="chat")
            c.control("begin_task", dict(objective="Build features", success_criteria=["done"], dag=graph()))
            c.enforce_stage_limit()
            def batch(count, prefix):
                return [dict(id=f"{prefix}{i}", function=dict(name="sandbox_exec", arguments=json.dumps(
                    dict(stage_id="implementation", summary="Implement", command="echo ok"))))
                    for i in range(count)]
            c.charge_stage_calls(batch(9, "a"), {"sandbox_exec"})
            c.enforce_stage_limit()  # completion grace
            c.control("marked_current_stage_partial", {"stage_id": "implementation", "node_id": "a", "summary": "failed"})
            c.control("retry_node", {"node_id": "a"})
            self.assertEqual(c.active_dag_node().retries, 1)
            c.charge_stage_calls(batch(7, "ar"), {"sandbox_exec"})
            state = c.task_state()
            self.assertEqual(state["active_stage"]["calls"], 9)
            self.assertEqual(state["active_stage"]["retry_calls"], 7)
            self.assertEqual(state["dag"]["stage_used"]["implementation"], 9)
            self.assertEqual(state["dag"]["stage_retry_used"]["implementation"], 7)
            self.assertEqual(state["dag"]["used_tools"], 16)
            self.assertTrue(all("calls" not in spec and "retry_calls" not in spec
                                for spec in state["dag"]["stage_specs"]))
            before = c.dag.to_dict()
            with self.assertRaises(ValueError):
                c.charge_stage_calls(batch(1, "ar"), {"sandbox_exec"})
            self.assertEqual(c.dag.to_dict(), before)
            c.outcomes["ar6"] = dict(failed=False, tool="sandbox_exec")
            c.control("marked_current_stage_done", dict(stage_id="implementation", node_id="a",
                      summary="done", evidence_ids=["ar6"]))
            c.charge_stage_calls(batch(9, "b"), {"sandbox_exec"})
            c.enforce_stage_limit()
            c.control("marked_current_stage_partial", {"stage_id": "implementation", "node_id": "b", "summary": "failed"})
            c.control("retry_node", {"node_id": "b"})
            self.assertEqual(c.active_dag_node().id, "b")
            self.assertEqual(c.active_dag_node().retries, 1)
            self.assertEqual(c.active_stage()["calls"], 18)
            self.assertEqual(c.active_stage()["retry_calls"], 7)
            c.charge_stage_calls(batch(1, "br"), {"sandbox_exec"})
            self.assertEqual(c.dag.retry_remaining(), 17)
            c.control("stop_task", {"reason": "pause"})
            # Simulate a previous checkpoint's stale/combined presentation
            # counters. Restore must use the verified DAG ledger only.
            saved = json.loads(journal.read_text())
            stage = next(s for s in saved["stages"] if s["id"] == "implementation")
            stage.update(calls=26, retry_calls=0)
            for spec in saved["dag"]["stage_specs"]:
                spec.update(calls=0, retry_calls=99)
            journal.write_text(json.dumps(saved))
            resumed = AgentControl("Build features", journal=Path(directory) / "resumed.json", context_id="chat")
            resumed.control("resume_task", {})
            self.assertEqual(resumed.dag.retry_remaining(), 17)
            self.assertEqual(resumed.active_stage()["calls"], 18)
            self.assertEqual(resumed.active_stage()["retry_calls"], 8)
            self.assertEqual(resumed.dag_node_available(resumed.active_dag_node(), resumed.active_stage()), 6)
            self.assertTrue(all("calls" not in spec and "retry_calls" not in spec
                                for spec in resumed.dag.stage_specs))
            self.assertEqual(resumed.dag.used_tools, 26)

    def test_corrupted_per_stage_ledger_cannot_silently_starve_siblings(self):
        p = build_dag(graph())
        exhaust(p, "a")
        p.retry("a")
        exhaust(p, "a")
        raw = p.to_dict()
        # Same aggregate but incorrect per-stage attribution.
        raw["stage_used"]["implementation"] -= 1
        raw["stage_used"]["delivery"] += 1
        with self.assertRaisesRegex(ValueError, "stage usage does not match node receipts"):
            DAGPlan.from_dict(raw)

    def test_direct_dag_charges_project_once(self):
        c = AgentControl("Build features")
        c.control("begin_task", dict(objective="Build features", success_criteria=["done"], dag=graph()))
        c.enforce_stage_limit()
        c.dag_action("charge", "a", count=2)
        self.assertEqual(c.active_stage()["calls"], 2)
        self.assertEqual(c.task_state()["active_stage"]["calls"], 2)
        self.assertEqual(c.snapshot()["dag"]["stage_used"]["implementation"], 2)
        self.assertEqual(c.dag.used_tools, 2)

    def test_sequential_ceiling_unchanged(self):
        c = AgentControl("Build features")
        steps = [dict(id=str(i), title=str(i), phase="implement", priority=0) for i in range(6)]
        c.control("begin_task", dict(objective="Build features", success_criteria=["done"], steps=steps))
        self.assertIsNone(c.dag)
        self.assertEqual(sum(s["budget"] for s in c.stages), GLOBAL_TOOL_BUDGET)
        self.assertEqual(GLOBAL_TOOL_BUDGET, 100)


if __name__ == "__main__":
    unittest.main()
