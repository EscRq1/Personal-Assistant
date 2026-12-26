import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from tools.gateway import ToolGateway, ToolValidationError, main_catalog, parse_arguments, tool_result
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS, CONTROL_NAMES, obj_schema
from memory.observer_graph import TOOLS as OBSERVER_TOOLS
from memory.graph_maintenance import _maintenance_gateway

MAIN = obj_schema("sandbox_exec", "Execute", {"command": {"type": "string"}}, ["command"])
SWARM = obj_schema("collect_workers", "Collect", {"task_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1}}, ["task_ids"])


def call(name, args, ident="call1"):
    return {"id": ident, "function": {"name": name, "arguments": json.dumps(args)}}


class GatewayTests(unittest.TestCase):
    def test_static_catalog_and_routes(self):
        schemas = [MAIN, SWARM, *TASK_TOOLS]
        original = copy.deepcopy(schemas)
        gate = main_catalog(schemas, CONTROL_NAMES, {"collect_workers"})
        self.assertEqual(gate.schemas(), original)
        returned = gate.schemas()
        returned[0]["function"]["name"] = "changed"
        self.assertEqual(gate.schemas(), original)
        handlers = {key: Mock(return_value=key) for key in ("ordinary", "swarm", "task")}
        self.assertEqual(gate.dispatch(call("sandbox_exec", {"command": "ls"}), handlers), "ordinary")
        self.assertEqual(gate.dispatch(call("collect_workers", {"task_ids": ["agent1"]}), handlers), "swarm")
        self.assertEqual(gate.dispatch(call("resume_task", {}), handlers), "task")
        for handler in handlers.values():
            handler.assert_called_once()

    def test_reject_bad_arguments_and_role_mismatch(self):
        gate = ToolGateway([([MAIN], "workspace", None)])
        execute = Mock()
        malformed = [call("sandbox_exec", {"command": 7}), call("sandbox_exec", {}),
                     call("sandbox_exec", {"command": "ls", "session": "other"}),
                     call("begin_task", {}), call("sandbox_exec", []),
                     {"function": {"name": "sandbox_exec", "arguments": '{"command":"a","command":"b"}'}},
                     {"function": {"name": "sandbox_exec", "arguments": '{"command":1e999}'}}]
        for bad in malformed:
            with self.subTest(bad=bad), self.assertRaises(ToolValidationError):
                gate.dispatch(bad, {"workspace": execute})
        execute.assert_not_called()
        other = ToolGateway([([MAIN], "workspace", None)])
        with self.assertRaises(ToolValidationError):
            other.invoke(gate.prepare(call("sandbox_exec", {"command":"ls"})), {"workspace":execute})
        execute.assert_not_called()

    def test_batch_validation_before_charging(self):
        gate = ToolGateway([([MAIN], "ordinary", None)])
        calls = [call("sandbox_exec", {"command": "ls"}), call("sandbox_exec", {"command": False}, "bad")]
        charge = Mock()
        with self.assertRaises(ToolValidationError):
            invocations = gate.prepare_batch(calls)
            charge(invocations)
        charge.assert_not_called()
        with self.assertRaises(ToolValidationError):
            gate.prepare_batch([calls[0]]*9,max_calls=8)
        handler = Mock(return_value=["result"])
        batch = gate.prepare_batch(calls[:1])
        self.assertEqual(gate.invoke_batch(batch, {"ordinary":handler}), ["result"])

    def test_task_control_keeps_domain_validation(self):
        control = AgentControl("Fix the project")
        gate = ToolGateway([(TASK_TOOLS,"task",None)])
        steps = [{"id":"inspect","title":"Inspect","phase":"explore","priority":3},
                 {"id":"deliver","title":"Deliver","phase":"finalize","priority":3}]
        handler = {"task":lambda inv: control.control(inv.name,inv.arguments)}
        gate.dispatch(call("begin_task",{"objective":"Fix","steps":steps,"success_criteria":["fixed"]}),handler)
        self.assertEqual(control.active_stage()["id"],"inspect")
        with self.assertRaises(ValueError):
            gate.dispatch(call("marked_current_stage_done",{"stage_id":"deliver","summary":"wrong stage"}),handler)
        self.assertEqual(control.active_stage()["id"],"inspect")
        self.assertEqual(control.active_stage()["calls"],0)

    def test_nested_task_schema_and_duplicate_binding(self):
        gate = ToolGateway([(TASK_TOOLS,"task",None)])
        handler = Mock()
        with self.assertRaises(ToolValidationError):
            gate.dispatch(call("begin_task",{"objective":"x","steps":[],"success_criteria":["x"]}),{"task":handler})
        handler.assert_not_called()
        with self.assertRaises(ValueError):
            ToolGateway([([MAIN],"one",None),([MAIN],"two",None)])

    def test_observer_isolated_and_maintenance_partial_validation(self):
        gate = ToolGateway([(OBSERVER_TOOLS,"observer",None)])
        with self.assertRaises(ToolValidationError):
            gate.prepare(call("sandbox_exec",{"command":"ls"}))
        m = _maintenance_gateway()
        inv = m.prepare(call("resolve_redundancy",{"decisions":[{"id":"valid"},42]}))
        self.assertEqual(len(inv.arguments["decisions"]),2)
        with self.assertRaises(ToolValidationError):
            m.prepare(call("resolve_redundancy",{"decisions":[{}]*5}))
        with self.assertRaises(ToolValidationError):
            m.prepare(call("submit_knowledge",{}))

    def test_receipts_and_arguments(self):
        self.assertEqual(parse_arguments({"x":1}),{"x":1})
        self.assertEqual(tool_result("id","name",{"ok":True})["tool_call_id"],"id")
        self.assertEqual(json.loads(tool_result("id","name",{"ok":True})["content"]),{"ok":True})


if __name__ == "__main__":
    unittest.main()
