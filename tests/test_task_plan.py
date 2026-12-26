import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS, obj_schema


def spec(ident, phase, priority):
    return {"id": ident, "title": ident, "phase": phase, "priority": priority}


def start(journal=None):
    c = AgentControl("Implement changes", journal=journal, context_id="chat")
    c.control("begin_task", {"objective": "Implement changes", "success_criteria": ["patch"],
                             "steps": [spec("inspect", "explore", 0), spec("edit", "implement", 0),
                                       spec("test", "verify", 0), spec("deliver", "finalize", 0)]})
    return c


def call(ident, stage, name="sandbox_exec", command="echo ok", **extras):
    args = {"stage_id": stage, "summary": "Perform stage work", "command": command, **extras}
    return {"id": ident, "function": {"name": name, "arguments": json.dumps(args)}}


def charge(c, calls):
    c.charge_stage_calls(calls, {"sandbox_exec", "repo_inspect"})


def done(c):
    stage = c.active_stage()
    # Fixtures simulating successful admitted executions, except where a
    # specific failed outcome was recorded by the test.
    for ident in stage["call_ids"]:
        c.outcomes.setdefault(ident, {"tool": "sandbox_exec", "failed": False})
    return c.control("marked_current_stage_done", {"stage_id": stage["id"], "summary": "Finished",
                      "evidence_ids": stage["call_ids"][-1:]})


class StageTests(unittest.TestCase):
    def test_phase_caps_and_hard_atomic_batch_limit(self):
        c = start()
        self.assertEqual([s["budget"] for s in c.stages], [18, 30, 10, 5])
        charge(c, [call(str(i), "inspect") for i in range(13)])
        self.assertIn("5 ordinary calls remain", c.stage_notice())
        with self.assertRaises(ValueError):
            charge(c, [call(str(i), "inspect") for i in range(13, 19)])
        self.assertEqual(c.active_stage()["calls"], 13)
        charge(c, [call(str(i), "inspect") for i in range(13, 18)])
        self.assertIsNone(c.enforce_stage_limit())
        self.assertEqual(c.active_stage()["id"], "inspect")
        c.control("marked_current_stage_partial", {"stage_id": "inspect", "summary": "unfinished"})
        self.assertEqual(c.active_stage()["id"], "edit")
        self.assertEqual(c.stages[0]["status"], "forced_partial")
        self.assertTrue(c.milestones[0]["automatic"])
        with self.assertRaises(ValueError):
            charge(c, [call("late", "inspect")])
        for _ in range(3):
            done(c)
        self.assertEqual(c.task_status, "partial")

    def test_schema_metadata_and_recovery_limits(self):
        c = start()
        ordinary = obj_schema("sandbox_exec", "run", {"command": {"type": "string"}}, ("command",))
        tools = c.task_tools([ordinary] + TASK_TOOLS)
        schema = tools[0]["function"]["parameters"]
        self.assertEqual(schema["properties"]["stage_id"]["enum"], ["inspect"])
        self.assertEqual(set(schema["required"]), {"command", "summary", "stage_id"})
        self.assertNotIn("stage_id", ordinary["function"]["parameters"]["properties"])
        with self.assertRaises(ValueError):
            charge(c, [call("bad", "inspect", summary="")])
        done(c)
        charge(c, [call(str(i), "edit", command="rg foo") for i in range(3)])
        with self.assertRaises(ValueError):
            charge(c, [call("extra", "edit", name="repo_inspect")])
        charge(c, [call("write", "edit", command="python edit.py")])
        self.assertEqual(c.active_stage()["calls"], 4)

    def test_prompt_catalog_is_stable_across_task_lifecycle(self):
        c = AgentControl("Implement changes")
        ordinary = obj_schema("sandbox_exec", "run", {"command": {"type": "string"}}, ("command",))
        tools = [ordinary, *TASK_TOOLS]
        first = json.dumps(c.prompt_tools(tools))
        c.control("begin_task", {"objective": "Implement changes", "success_criteria": ["patch"],
                                 "steps": [spec("edit", "implement", 0), spec("deliver", "finalize", 0)]})
        self.assertEqual(json.dumps(c.prompt_tools(tools)), first)
        c.revised("Add a test")
        self.assertEqual(json.dumps(c.prompt_tools(tools)), first)
        done(c)
        self.assertEqual(json.dumps(c.prompt_tools(tools)), first)
        done(c)
        self.assertEqual(c.task_status, "completed")
        self.assertEqual(json.dumps(c.prompt_tools(tools)), first)
        schema = c.prompt_tools(tools)[0]["function"]["parameters"]
        self.assertNotIn("enum", schema["properties"]["stage_id"])
        self.assertEqual(schema["required"], ["command"])
        self.assertNotIn("stage_id", ordinary["function"]["parameters"]["properties"])
        manual = AgentControl("Manual", routing_enabled=False)
        self.assertEqual(manual.prompt_tools(tools), [ordinary])

    def test_update_only_on_user_revision_and_no_reset(self):
        c = start()
        charge(c, [call("one", "inspect")])
        with self.assertRaises(ValueError):
            c.control("update_task", {"steps": [spec("new", "implement", 0)]})
        c.revised("Add a test")
        with self.assertRaises(ValueError):
            c.control("update_task", {"steps": [spec("inspect", "implement", 0)]})
        c.control("update_task", {"steps": [spec("new", "implement", 0), spec("verify", "verify", 2)]})
        self.assertEqual(c.active_stage()["calls"], 1)
        self.assertFalse(c.plan_update_allowed)
        with self.assertRaises(ValueError):
            c.control("update_task", {})
        with self.assertRaises(ValueError):
            c.control("complete_task", {"status": "completed", "summary": "bypass"})

    def test_pause_resume_and_approved_cancel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c = start(root/"first.json")
            charge(c, [call("one", "inspect")])
            c.control("task_checkpoint", {"stage_id": "inspect", "summary": "Found files", "next_action": "edit"})
            c.control("stop_task", {"reason": "pause"})
            restored = AgentControl("Resume", journal=root/"second.json", context_id="chat")
            restored.control("resume_task", {})
            self.assertEqual(restored.active_stage()["calls"], 1)
            self.assertEqual(restored.active_stage()["tool_counts"], {"sandbox_exec": 1})
            self.assertEqual(restored.logical_task_id, c.logical_task_id)
            self.assertEqual(restored.milestones[0]["next_action"], "edit")
            with self.assertRaises(ValueError):
                restored.control("cancel_task", {"reason": "blocked"})
            self.assertEqual(restored.task_status, "active")
            restored.control("cancel_task", {"reason": "blocked"}, cancellation_approved=True)
            self.assertEqual(restored.task_status, "cancelled")
            third = AgentControl("Resume", journal=root/"third.json", context_id="chat")
            with self.assertRaises(RuntimeError):
                third.control("resume_task", {})

    def test_rejected_round_penalty_and_failed_evidence(self):
        c = start()
        charge(c, [call("bad", "inspect")])
        c.observe("sandbox_exec", "bad", {"stage_id": "inspect"}, {"exit_code": 1})
        with self.assertRaises(ValueError):
            done(c)
        for _ in range(5):
            c.reject_stage_attempt()
        self.assertEqual(c.enforce_stage_limit()["active_stage"]["id"], "edit")
        self.assertEqual(c.stages[0]["status"], "forced_partial")
        self.assertIn("stage_gate_rejected", c.flags)

    def test_final_forced_and_acceptance_failed(self):
        c = start()
        for _ in range(3):
            done(c)
        charge(c, [call(str(i), "deliver") for i in range(5)])
        c.enforce_stage_limit()
        c.control("marked_current_stage_partial", {"stage_id": "deliver", "summary": "unfinished"})
        self.assertEqual(c.task_status, "partial")
        self.assertEqual(c.stages[-1]["status"], "forced_partial")
        c = start()
        c.acceptance = [{"type": "command", "command": "pytest"}]
        for _ in range(4):
            done(c)
        self.assertEqual(c.task_status, "checking")
        c.apply_verification([{"status": "failed"}])
        self.assertEqual(c.task_status, "partial")
        self.assertIn("acceptance_failed", c.flags)


if __name__ == "__main__":
    unittest.main()
