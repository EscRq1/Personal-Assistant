"""Run with Python 3.12+, requests and colorama. No weights or GPU required."""
import asyncio
import io
from contextlib import redirect_stdout
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assistant/src"))
from swarm.agent_config import AgentConfig
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS, obj_schema
from resources.inference_router import create_router
from resources.resource_manager import ResourceManager
from resources.router_process import _session_members
from swarm.shared_model_client import SharedModelClient
from common.user_approvals import TOOL_ACCESS, ask_tool_access, ask_desktop_access

# Keep the real controller, watchdog, client, resource and router code. Exclude
# unrelated desktop, sandbox and retrieval imports from this CPU-only suite.
with patch.dict(sys.modules, {k: MagicMock() for k in (
    "desktop.manager", "sandbox.package_requests", "tools.desktop_tools",
    "tools.web_search", "tools.current_chat_search", "tools.tool_registry", "tools.execute",
    "memory.memory_manager", "tools.estimate_tokens", "sandbox.tools", "swarm.live_swarm")}):
    import assistant as assistant_module
    from assistant import Controller, ExecutionContext, ToolController


class StageDispatchTests(unittest.TestCase):
    def assert_stable_prompt(self, payloads):
        first = json.dumps(payloads[0]["tools"], ensure_ascii=False)
        for p in payloads:
            self.assertEqual(json.dumps(p["tools"], ensure_ascii=False), first)
            self.assertEqual(p["tool_choice"], "auto")
        for old, new in zip(payloads, payloads[1:]):
            self.assertEqual(new["messages"][:len(old["messages"])], old["messages"])

    def test_prompt_audit_distinguishes_budget_from_template_changes(self):
        controller = Controller.__new__(Controller)
        ctx = ExecutionContext()
        payload = {"messages": [{"role": "user", "content": "private"}],
                   "tools": TASK_TOOLS, "tool_choice": "auto",
                   "thinking_budget_tokens": 4096, "reasoning_effort": "high"}
        output = io.StringIO()
        with patch.dict(os.environ, ASSISTANT_PROMPT_AUDIT="1"), redirect_stdout(output):
            controller._audit_update_prompt(ctx, payload)
            controller._audit_update_prompt(ctx, dict(payload, thinking_budget_tokens=2048))
            controller._audit_update_prompt(ctx, dict(payload, tools=[], thinking_budget_tokens=2048))
        lines = output.getvalue().splitlines()
        self.assertIn("changed_fields=thinking_budget_tokens", lines[1])
        self.assertIn("changed_fields=tools", lines[2])
        self.assertNotIn("private", output.getvalue())

    def test_permission_grant_revocation_and_independent_memory_keep_catalog(self):
        async def run():
            controller = Controller.__new__(Controller)
            controller.desktop = MagicMock(enabled=False)
            controller.assistant_model = "assistant"
            tc = controller.tool_controller = ToolController.__new__(ToolController)
            tc.tools = [obj_schema(name, "Test", {}) for actual, ask in TOOL_ACCESS.values()
                        for name in sorted(actual | {ask})]
            tc.tools += [obj_schema("sandbox_exec", "Test", {})]
            tc.compress_web_batch = lambda results: results
            ctx = ExecutionContext()
            ctx.adaptive_routing = False
            ctx.tool_calling_budget = 40
            ctx.chat_id = "static-permission-test"
            actions = [
                ("web_call",),  # No access.
                ("ask_web_access", "web_call"),  # Atomic rejection; no approval or search.
                ("ask_web_access",),
                ("ask_web_access",),  # Already granted, no duplicate approval.
                ("web_call",),
                ("web_call",),  # Revoke while streaming this call.
                ("memory_call",),  # Explicit tool still needs approval with automatic RAG off.
                ("memory_call",),
                ("ask_memory_access",),  # Explicit approval independent of automatic RAG.
                ("memory_call",),
                ("ask_desktop_access",),
                ("desktop_observe",),
                ("desktop_act",),  # Revoke while streaming this call.
                ("ask_desktop_access",),  # This time the user denies.
                ("desktop_observe",),
                (),
            ]
            payloads, executed = [], []
            async def stream(payload, owner, ctx, accumulated_tools):
                payloads.append(json.loads(json.dumps(payload)))
                round_no = len(payloads)
                if round_no == 6:
                    ctx.web_access = False
                    ctx.extended_rag = False
                if round_no == 13:
                    ctx.desktop_access = False
                for i, name in enumerate(actions[round_no-1]):
                    accumulated_tools[i] = {"id": f"call_{round_no}_{i}", "type": "function",
                        "function": {"name": name, "arguments": '{"reason":"Test access"}'}}
                if not actions[round_no-1]:
                    yield "Final"

            def execute(calls):
                results = []
                for call in calls:
                    name = call["function"]["name"]
                    executed.append(name)
                    if name == "ask_desktop_access":
                        result = ask_desktop_access(ctx, "Test access")
                    elif name.startswith("ask_"):
                        result = ask_tool_access(ctx, name.split("_")[1], "Test access")
                    else:
                        result = {"status": "ok"}
                    results.append({"tool_call_id": call["id"], "name": name,
                                    "content": json.dumps(result)})
                return results

            controller._stream_llm_with_tools = stream
            with tempfile.TemporaryDirectory() as tmp, patch.object(
                    assistant_module, "main_journal", return_value=Path(tmp)/"task.json"), \
                    patch.object(tc, "execute_tool_calls", side_effect=execute), \
                    patch.object(assistant_module, "prepare_desktop_results", side_effect=lambda r: r), \
                    patch.object(assistant_module, "append_tool_results", side_effect=lambda m, r, _: m.extend({"role": "tool", **x} for x in r)), \
                    patch.object(assistant_module.approvals, "request", side_effect=["approved", "approved", "approved", "denied"]) as approve, redirect_stdout(io.StringIO()):
                result = [part async for part in controller.callAssistant("Test access", ctx)]
            self.assertEqual([part for part in result if isinstance(part, str)], ["Final"])
            self.assert_stable_prompt(payloads)
            self.assertEqual(executed, ["ask_web_access", "web_call", "ask_memory_access", "memory_call",
                                        "ask_desktop_access", "desktop_observe", "ask_desktop_access"])
            self.assertEqual(approve.call_count, 4)
            self.assertEqual({t["function"]["name"] for t in payloads[0]["tools"]},
                             {t["function"]["name"] for t in tc.tools})
            def state(payload):
                notices = [m["content"] for m in payload["messages"]
                           if isinstance(m.get("content"), str) and m["content"].startswith("Backend tool access state")]
                return json.JSONDecoder().raw_decode(notices[-1].split(": ", 1)[1])[0]
            self.assertEqual(state(payloads[0])["web"]["state"], "approval_required")
            self.assertEqual(state(payloads[3])["web"]["state"], "granted")
            self.assertEqual(state(payloads[6])["web"]["state"], "approval_required")
            self.assertEqual(state(payloads[6])["memory"]["state"], "approval_required")
            self.assertEqual(state(payloads[9])["memory"]["state"], "granted")
            self.assertEqual(state(payloads[11])["desktop"]["state"], "granted")
            self.assertEqual(state(payloads[13])["desktop"]["state"], "approval_required")
            self.assertIn("permission_gate", str(payloads[-1]["messages"]))
        asyncio.run(run())

    def test_completed_task_rejects_final_tool_call_and_preserves_catalog(self):
        async def run():
            controller = Controller.__new__(Controller)
            controller.desktop = MagicMock(enabled=False)
            controller.assistant_model = "assistant"
            tc = controller.tool_controller = ToolController.__new__(ToolController)
            tc.get_available_tools = MagicMock(return_value=[*TASK_TOOLS,
                obj_schema("sandbox_exec", "run", {"command": {"type": "string"}}, ("command",))])
            ctx = ExecutionContext()
            ctx.chat_id = "cache-test"
            steps = [{"id": "edit", "title": "Edit", "phase": "implement", "priority": 3},
                     {"id": "deliver", "title": "Deliver", "phase": "finalize", "priority": 3}]
            actions = [
                ("begin_task", {"objective": "Patch", "steps": steps, "success_criteria": ["patch"]}),
                ("update_task", {"objective": "Reset task without permission"}),
                ("marked_current_stage_done", {"stage_id": "edit", "summary": "Edited"}),
                ("marked_current_stage_done", {"stage_id": "deliver", "summary": "Delivered"}),
                ("sandbox_exec", {"command": "must not run"}),
                ("cancel_task", {"reason": "must not request approval"}),
                None,
            ]
            payloads = []
            finals = []
            async def stream(payload, owner, ctx, accumulated_tools):
                payloads.append(json.loads(json.dumps(payload)))
                finals.append(ctx._final_reporting)
                action = actions.pop(0)
                if action:
                    name, args = action
                    accumulated_tools[0] = {"id": f"call_{len(payloads)}", "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)}}
                else:
                    yield "<an"
                    yield "swer>Final</answer>"

            controller._stream_llm_with_tools = stream
            with tempfile.TemporaryDirectory() as tmp, patch.object(
                    assistant_module, "main_journal", return_value=Path(tmp)/"task.json"), \
                    patch.object(tc, "execute_tool_calls") as execute, \
                    patch.object(assistant_module.approvals, "request") as approve, redirect_stdout(io.StringIO()):
                result = [part async for part in controller.callAssistant("Please handle this", ctx)]
            self.assertEqual([part for part in result if isinstance(part, str)], ["Final"])
            self.assertEqual(ctx.agent_control.task_status, "completed")
            self.assertEqual(finals, [False] * 4 + [True] * 3)
            self.assert_stable_prompt(payloads)
            self.assertIn("stage_gate", str(payloads[2]["messages"]))
            self.assertIn("final_response_only", str(payloads[-1]["messages"]))
            execute.assert_not_called()
            approve.assert_not_called()
            self.assertFalse(actions)
        asyncio.run(run())

    def test_main_loop_rejects_missing_stage_and_accepts_partial_at_limit(self):
        async def run():
            controller = Controller.__new__(Controller)
            controller.desktop = MagicMock(enabled=False)
            controller.assistant_model = "assistant"
            tc = controller.tool_controller = ToolController.__new__(ToolController)
            tc.get_available_tools = MagicMock(return_value=[*TASK_TOOLS,
                obj_schema("sandbox_exec", "run", {"command": {"type": "string"}}, ("command",))])
            tc.compress_web_batch = lambda results: results
            ctx = ExecutionContext()
            ctx.chat_id = "test-chat"
            ctx.tool_calling_budget = 30
            steps = [
                {"id": "inspect", "title": "Inspect", "phase": "explore", "priority": 3},
                {"id": "deliver", "title": "Deliver", "phase": "finalize", "priority": 3},
            ]
            actions = [
                ("begin_task", {"objective": "Patch", "steps": steps, "success_criteria": ["patch"]}),
                ("sandbox_exec", {"command": "ls", "summary": "Missing stage"}),
                *[("sandbox_exec", {"command": f"echo {i}", "summary": "Inspecting", "stage_id": "inspect"})
                  for i in range(5)],
                ("marked_current_stage_partial", {"stage_id": "inspect", "summary": "Inspection incomplete"}),
                ("marked_current_stage_done", {"stage_id": "deliver", "summary": "Delivered"}),
                None,
            ]
            payloads = []
            async def stream(payload, owner, ctx, accumulated_tools):
                payloads.append(json.loads(json.dumps(payload)))
                action = actions.pop(0)
                if action:
                    name, args = action
                    accumulated_tools[0] = {"id": f"call_{len(payloads)}", "type": "function",
                                            "function": {"name": name, "arguments": json.dumps(args)}}
                else:
                    yield "Final"
            controller._stream_llm_with_tools = stream
            executed = []
            def execute(calls):
                for call in calls:
                    args = json.loads(call["function"]["arguments"])
                    self.assertEqual(set(args), {"command"})
                    executed.append(args)
                return [{"tool_call_id": call["id"], "content": json.dumps({"exit_code": 0, "stdout": str(len(executed))})}
                        for call in calls]
            def append(messages, results, _builder):
                messages.extend({"role": "tool", **result} for result in results)
            with tempfile.TemporaryDirectory() as tmp, patch.object(assistant_module, "main_journal", return_value=Path(tmp)/"task.json"), \
                 patch.object(assistant_module, "execute_tool_calls", side_effect=execute), \
                 patch.object(assistant_module, "prepare_desktop_results", side_effect=lambda results: results), \
                 patch.object(assistant_module, "append_tool_results", side_effect=append):
                terminal = io.StringIO()
                with redirect_stdout(terminal):
                    result = [part async for part in controller.callAssistant("Please handle this", ctx)]
                logs = terminal.getvalue()
                for event in ("[TASK][model][begin_task][requested]", "[TASK][model][begin_task][ok]",
                              "[TASK][backend][stage_gate][rejected]", "[TASK][backend][stage_budget][warning]",
                              "[TASK][backend][task_checkpoint][recorded]", "[TASK][model][stage_advance][forced_partial]",
                              "[TASK][model][marked_current_stage_done][requested]", "[TASK][model][marked_current_stage_done][ok]",
                              "[TASK][backend][task_status][partial]"):
                    self.assertIn(event, logs)
                stage_packets = []
                work_packets = []
                while not ctx.stream_queue.empty():
                    _, packet = ctx.stream_queue.get_nowait()
                    if "backend_stage" in packet:
                        stage_packets.append(packet["backend_stage"])
                    if "work_event" in packet:
                        work_packets.append(packet["work_event"])
                self.assertTrue(any(p["tool"] == "sandbox_exec" and p["task_control"] is False for p in work_packets))
                self.assertTrue(any(p["tool"] == "marked_current_stage_done" and p["task_control"] is True for p in work_packets))
                task_packets = [p for p in stage_packets if p["tool"] != "sandbox_exec"]
                self.assertEqual(len(task_packets), 3)
                self.assertEqual(task_packets[0], {"tool": "begin_task", "summary": "Task workload initialized by the model."})
                self.assertEqual(task_packets[1]["tool"], "stage_advance")
                self.assertEqual(task_packets[1]["status"], "forced_partial")
                self.assertIn("MODEL · FORCED_PARTIAL", task_packets[1]["summary"])
                self.assertIn("sandbox_exec × 5", task_packets[1]["summary"])
                self.assertEqual(task_packets[2]["tool"], "stage_advance")
                self.assertEqual(task_packets[2]["status"], "done")
                self.assertIn("MODEL · DONE", task_packets[2]["summary"])
                self.assertIn("Tools (admitted): none", task_packets[2]["summary"])
                self.assertIn("[TASK][model][stage_advance][done]", logs)
                self.assertEqual([part for part in result if isinstance(part, str)], ["Final"])
                self.assertEqual(len(executed), 5)
                self.assertEqual(ctx.agent_control.stages[0]["status"], "forced_partial")
                self.assertEqual(ctx.agent_control.stages[1]["status"], "done")
                self.assertEqual(ctx.agent_control.task_status, "partial")
                self.assertTrue(ctx._final_reporting)
                self.assert_stable_prompt(payloads)
                self.assertIn("Final response only", str(payloads[-1]["messages"]))
                self.assertEqual(ctx.agent_control.stages[0]["calls"], 5)
                self.assertTrue(ctx.agent_control.outcomes["call_2"]["denied"])
                self.assertFalse(actions)
        asyncio.run(run())


    def test_manual_budget_only_when_routing_disabled(self):
        async def run(enabled, expected_calls):
            controller = Controller.__new__(Controller)
            controller.desktop = MagicMock(enabled=False)
            controller.assistant_model = "assistant"
            tc = controller.tool_controller = ToolController.__new__(ToolController)
            tc.get_available_tools = MagicMock(return_value=[*TASK_TOOLS,
                obj_schema("sandbox_exec", "run", {"command": {"type": "string"}}, ("command",))])
            tc.compress_web_batch = lambda results: results
            ctx = ExecutionContext()
            ctx.adaptive_routing = enabled
            ctx.tool_calling_budget = 1
            payloads, executed = [], []

            async def stream(payload, owner, ctx, accumulated_tools):
                payloads.append(json.loads(json.dumps(payload)))
                if not ctx._final_reporting and len(executed) < 2:
                    accumulated_tools[0] = {"id": f"call_{len(payloads)}", "type": "function",
                        "function": {"name": "sandbox_exec", "arguments": json.dumps({"command": f"cat file{len(payloads)}"})}}
                else:
                    yield "Final"

            def execute(calls):
                executed.extend(calls)
                return [{"tool_call_id": call["id"], "content": json.dumps({"exit_code": 0, "stdout": call["id"]})}
                        for call in calls]

            controller._stream_llm_with_tools = stream
            with tempfile.TemporaryDirectory() as tmp, patch.object(assistant_module, "main_journal", return_value=Path(tmp)/"task.json"), \
                 patch.object(assistant_module, "execute_tool_calls", side_effect=execute), \
                 patch.object(assistant_module, "prepare_desktop_results", side_effect=lambda results: results), \
                 patch.object(assistant_module, "append_tool_results", side_effect=lambda messages, results, _: messages.extend({"role": "tool", **r} for r in results)), \
                 redirect_stdout(io.StringIO()):
                result = [part async for part in controller.callAssistant("Inspect files", ctx)]
            self.assertEqual([part for part in result if isinstance(part, str)], ["Final"])
            self.assertEqual(len(executed), expected_calls)
            if enabled:
                self.assertIn("remaining routing budget: 19 points", str(payloads[-1]["messages"]))
            else:
                self.assertTrue(ctx._final_reporting)
                self.assert_stable_prompt(payloads)
                self.assertNotIn("begin_task", str(payloads[0]["tools"]))
                self.assertNotIn("Backend pre-task routing", str(payloads[-1]["messages"]))

        asyncio.run(run(True, 2))
        asyncio.run(run(False, 1))

    def test_advisory_then_penalized_mandatory_gate(self):
        async def run():
            controller = Controller.__new__(Controller)
            controller.desktop = MagicMock(enabled=False)
            controller.assistant_model = "assistant"
            tc = controller.tool_controller = ToolController.__new__(ToolController)
            tc.get_available_tools = MagicMock(return_value=[*TASK_TOOLS,
                obj_schema("sandbox_exec", "run", {"command": {"type": "string"}}, ("command",))])
            tc.compress_web_batch = lambda results: results
            ctx = ExecutionContext()
            ctx.tool_calling_budget = 1  # Ignored in adaptive mode.
            commands = [f"cat f{i}" for i in range(7)] + [f"touch f{i}" for i in range(4)]
            rounds = 0
            advisory_observed = False

            async def stream(payload, owner, ctx, accumulated_tools):
                nonlocal rounds, advisory_observed
                rounds += 1
                if rounds == 8:
                    self.assertIn("Backend routing advisory", str(payload["messages"]))
                    advisory_observed = True
                if commands:
                    accumulated_tools[0] = {"id": f"call_{rounds}", "type": "function",
                        "function": {"name": "sandbox_exec", "arguments": json.dumps({"command": commands.pop(0)})}}
                elif rounds == 12:
                    self.assertIn("begin_task", [t["function"]["name"] for t in payload["tools"]])
                    self.assertIn("only permitted action", str(payload["messages"]))
                    self.assertIn("Use 2–3 remaining stages", str(payload["messages"]))
                    self.assertEqual(payload["tools"][0]["function"]["parameters"]["properties"]["steps"]["maxItems"], 6)
                    yield "Ignored gate"  # Backend fallback must also honor the penalty.
                elif rounds == 13:
                    self.assertEqual(ctx.agent_control.routing_penalty, "skip_explore")
                    self.assertEqual([s["phase"] for s in ctx.agent_control.stages], ["implement", "verify", "finalize"])
                    accumulated_tools[0] = {"id": "pause", "type": "function",
                        "function": {"name": "stop_task", "arguments": '{"reason":"Pause test"}'}}
                else:
                    self.assertEqual(payload["tool_choice"], "auto")
                    self.assertTrue(ctx._final_reporting)
                    yield "Paused"

            controller._stream_llm_with_tools = stream
            with tempfile.TemporaryDirectory() as tmp, patch.object(assistant_module, "main_journal", return_value=Path(tmp)/"task.json"), \
                 patch.object(assistant_module, "execute_tool_calls", side_effect=lambda calls: [{"tool_call_id": c["id"], "content": json.dumps({"exit_code": 0, "stdout": c["id"]})} for c in calls]), \
                 patch.object(assistant_module, "prepare_desktop_results", side_effect=lambda results: results), \
                 patch.object(assistant_module, "append_tool_results", side_effect=lambda messages, results, _: messages.extend({"role": "tool", **r} for r in results)), \
                 redirect_stdout(io.StringIO()):
                result = [part async for part in controller.callAssistant("Inspect files", ctx)]
            self.assertTrue(advisory_observed)
            self.assertEqual([part for part in result if isinstance(part, str)], ["Paused"])
            self.assertEqual(ctx.agent_control.task_status, "paused")
        asyncio.run(run())

    def test_backend_fallback_logs_initialization_only_in_bubble(self):
        async def run():
            controller = Controller.__new__(Controller)
            controller.desktop = MagicMock(enabled=False)
            controller.assistant_model = "assistant"
            tc = controller.tool_controller = ToolController.__new__(ToolController)
            tc.get_available_tools = MagicMock(return_value=TASK_TOOLS)
            ctx = ExecutionContext()
            ctx.chat_id = "test-chat"
            ctx.tool_calling_budget = 10
            rounds = 0

            async def stream(payload, owner, ctx, accumulated_tools):
                nonlocal rounds
                rounds += 1
                if rounds == 1:
                    self.assertIn("begin_task", [t["function"]["name"] for t in payload["tools"]])
                    self.assertIn("only permitted action", str(payload["messages"]))
                    yield "Ignored required tool"
                elif rounds == 2:
                    accumulated_tools[0] = {"id": "pause", "type": "function",
                        "function": {"name": "stop_task", "arguments": '{"reason":"User requested pause"}'}}
                else:
                    self.assertEqual(payload["tool_choice"], "auto")
                    self.assertTrue(ctx._final_reporting)
                    yield "Paused"
            controller._stream_llm_with_tools = stream
            terminal = io.StringIO()
            with tempfile.TemporaryDirectory() as tmp, patch.object(
                    assistant_module, "main_journal", return_value=Path(tmp)/"fallback.json"), redirect_stdout(terminal):
                result = [part async for part in controller.callAssistant(
                    "Implement the backend task controller, refactor the frontend graph and fix the existing "
                    "worker reporting edges. Add regression tests for the new runtime rules and ensure existing "
                    "tools retain their behavior. Output a standalone .patch file.", ctx)]
            self.assertEqual([part for part in result if isinstance(part, str)], ["Paused"])
            self.assertIn("[TASK][backend][begin_task][requested]", terminal.getvalue())
            self.assertIn("[TASK][backend][begin_task][ok]", terminal.getvalue())
            self.assertIn("[TASK][model][stop_task][requested]", terminal.getvalue())
            self.assertIn("[TASK][model][stop_task][ok]", terminal.getvalue())
            self.assertIn("[TASK][backend][task_status][paused]", terminal.getvalue())
            self.assertEqual(ctx.stream_queue.get_nowait()[1]["backend_stage"],
                             {"tool": "begin_task", "summary": "Task workload initialized by the backend."})
            work_packets = []
            while not ctx.stream_queue.empty():
                _, packet = ctx.stream_queue.get_nowait()
                self.assertIn("work_event", packet)
                work_packets.append(packet["work_event"])
            self.assertTrue(any(p["tool"] == "stop_task" for p in work_packets))
        asyncio.run(run())


class EngineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="inference paths ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        env = patch.dict(os.environ, ASSISTANT_ROUTER_PORT=str(self.port),
                         XDG_CONFIG_HOME=str(self.root), PYTHON=sys.executable)
        env.start()
        self.addCleanup(env.stop)
        for filename in ["build/bin/llama-server", "bin/basalt", "terminal/.venv/bin/python"]:
            path = self.root / filename
            path.parent.mkdir(parents=True)
            shutil.copy(Path(__file__).with_name("engine_server.py"), path)
            path.chmod(0o755)
        script = self.root / "terminal/serve/server.py"
        script.parent.mkdir()
        script.touch()
        (self.root / "llama.ini").write_text("[*]\n[assistant]\n[observer]\n")
        names = ("assistant", "observer")
        for name in names:
            (self.root / (name + ".json")).write_text(json.dumps(
                {"model_name": "actual " + name, "exe": "fixture", "args": []}))
        (self.root / "strata.json").write_text(json.dumps(
            {"profiles": {n: n + ".json" for n in names}}))
        (self.root / "basalt.json").write_text(json.dumps(
            {"version": 2, "models": [{"model": n + ".basalt", "alias": n} for n in names]}))
        for engine in ("llama", "strata", "basalt"):
            os.environ[engine.upper() + "_DIR"] = str(self.root)
            os.environ[engine.upper() + "_CONFIG"] = str(self.root / (
                "llama.ini" if engine == "llama" else engine + ".json"))

    def router(self, name):
        os.environ["ASSISTANT_ENGINE"] = name
        router = create_router()
        self.addCleanup(router.kill)
        return router

    def test_switch_and_workers(self):
        for name in ("llama", "strata", "basalt"):
            with self.subTest(engine=name):
                router = self.router(name)
                router.start()
                resources = ResourceManager(router.url)
                resources.router = router
                resources.reconcile()
                resources.acquire("assistant")
                pid = router.process.pid
                self.assertEqual(pid, os.getpgid(pid))
                resources.acquire("assistant")
                self.assertEqual(pid, router.process.pid)
                cancel = threading.Event()
                cfg = AgentConfig.load()
                with resources.shared_agent_batch("assistant", 9, 2, cancel) as sessions, sessions.reserve(1, cancel):
                    with self.assertRaises(RuntimeError):
                        resources.acquire("observer")
                    client = SharedModelClient(cfg, cfg.workers[0], self.root / "log",
                                               router_url=router.url, router=router)
                    try:
                        message, finish = client.complete([{"role": "user", "content": "Hi"}], [], cancel, 8)
                        self.assertEqual((message["content"], finish), ("OK", "stop"))
                        client.wait_idle(cancel, 1)
                    finally:
                        client.close()
                with self.assertRaises(RuntimeError):
                    with resources.shared_agent_batch("assistant", 10, 2, cancel):
                        self.fail("too few slots")
                resources.acquire("observer")
                self.assertEqual(pid != router.process.pid, name == "strata")
                self.assertTrue(resources._is_loaded("observer"))
                self.assertFalse(resources._is_loaded("assistant"))
                from resources.background_model_manager import BackgroundModelManager
                model = Mock()
                model.rerank.return_value = []
                cpu = BackgroundModelManager(factory=lambda **kwargs: model)
                cpu.rerank("q", ["doc"])
                self.assertTrue(resources._is_loaded("observer"))
                cpu.close()
                with self.assertRaises(ValueError):
                    resources.acquire("jina")
                router.terminate()
                self.assertIsNone(router.process_group_id)

    def test_main_adaptive_effort_negotiates_after_load(self):
        async def run_case(name, menu, expected, final):
            budget = 1536 if final else 2048
            with patch.dict(os.environ, EXPECT_EFFORT=expected, EXPECT_THINKING_BUDGET=str(budget)):
                router = self.router(name)
                router.start()
                controller = Controller.__new__(Controller)
                controller.resources = ResourceManager(router.url)
                controller.resources.router = controller.router = router
                controller.assistant_model = "assistant"
                controller.chat_endpoint = router.url + "/v1/chat/completions"
                controller.request_timeout = 4
                ctx = ExecutionContext()
                ctx.model = "assistant"
                ctx.assistant_thinking_mode = menu
                ctx.agent_control = AgentControl("Consider this")
                ctx.agent_control.begin_round()
                if final:
                    ctx.agent_control.end_round()
                    ctx.agent_control.begin_round()
                ctx._final_reporting = final
                output = []
                try:
                    async for token in controller._stream_llm_with_tools(
                            {"model": "assistant", "stream": True, "tool_choice": "auto"},
                            "assistant", ctx, {}):
                        output.append(token)
                    self.assertEqual(output, ["OK"])
                    self.assertEqual(ctx.agent_control.effective_effort_ceiling, expected)
                    self.assertEqual(ctx.agent_control.last_policy["reasoning_effort"], expected)
                    self.assertEqual(ctx.agent_control.last_policy["thinking_budget_tokens"], budget)
                finally:
                    router.terminate()

        for name, menu, expected in [("llama", "high", "medium"),
                                      ("strata", "xhigh", "high"),
                                      ("basalt", "xhigh", "high")]:
            for final in (False, True):
                with self.subTest(engine=name, final=final):
                    asyncio.run(run_case(name, menu, expected, final))

    def test_abort_and_restore(self):
        for name in ("llama", "strata", "basalt"):
            with self.subTest(engine=name):
                asyncio.run(self.abort_requests(name))

    async def abort_requests(self, name):
        router = self.router(name)
        router.start()
        controller = Controller.__new__(Controller)
        controller.resources = ResourceManager(router.url)
        controller.resources.router = controller.router = router
        controller.assistant_model = "assistant"
        controller.chat_endpoint = router.url + "/v1/chat/completions"
        controller.request_timeout = 4
        controller.resources.acquire("assistant")
        for phase in ("decode", "prefill"):
            pid = router.process.pid
            ctx = ExecutionContext()
            ctx.model = "assistant"
            watcher = asyncio.create_task(ctx.abort_event_observer(controller))
            payload = dict(model="assistant", stream=True, stall=phase, id_slot=0)
            async def consume():
                async for _ in controller._stream_llm_with_tools(payload, "assistant", ctx, {}):
                    pass
            task = asyncio.create_task(consume())
            async with asyncio.timeout(6):
                while not ctx.llm_active.is_set() or ctx.llm_phase != phase:
                    if task.done():
                        await task
                        self.fail("request ended too early")
                    await asyncio.sleep(0.01)
                ctx.cancel_event.set()
                await watcher
                await task
            self.assertEqual(ctx.router_restart_required.is_set(), phase == "prefill")
            controller._restart_router_and_restore_model(ctx)
            self.assertEqual(pid == router.process.pid, phase == "decode")
            self.assertTrue(controller.resources._is_loaded("assistant"))
        router.terminate()

    def test_cancel_cold_load(self):
        for engine in ("strata", "basalt"):
            marker = self.root / engine
            os.environ["STALL_MARKER"] = str(marker)
            router = self.router(engine)
            router.start()
            resources = ResourceManager(router.url)
            resources.router = router
            cancel = threading.Event()
            def trigger():
                for _ in range(200):
                    if marker.exists():
                        break
                    if cancel.wait(0.02):
                        return
                cancel.set()
            watcher = threading.Thread(target=trigger)
            watcher.start()
            with self.assertRaises(InterruptedError):
                resources.acquire("assistant", cancel=cancel)
            watcher.join()
            self.assertTrue(marker.exists())
            self.assertIsNone(router.process)
            del os.environ["STALL_MARKER"]
            resources.acquire("assistant")
            self.assertTrue(resources._is_loaded("assistant"))
            router.terminate()

    def test_session_cleanup(self):
        for fail in ("", "1"):
            os.environ.update(CHILD_FILE=str(self.root / "child"), STARTUP_FAIL=fail)
            router = self.router("basalt")
            if fail:
                with self.assertRaises(RuntimeError):
                    router.start()
            else:
                router.start()
                sid = router.process.pid
                router.kill()
                self.assertEqual(list(_session_members(sid)), [])
            child = int((self.root / "child").read_text())
            stat = Path(f"/proc/{child}/stat")
            if stat.exists():
                self.assertEqual(stat.read_text().rsplit(") ", 1)[1].split()[0], "Z")
            self.assertIsNone(router.process)

    def test_busy_port(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", self.port))
            sock.listen()
            router = self.router("llama")
            with self.assertRaises(OSError):
                router.start()
            self.assertIsNone(router.process)

    def test_config_and_launchers(self):
        for name in ("llama", "basalt", "strata"):
            subprocess.run([ROOT / "setup.sh", "--" + name, "--configure-only"], check=True)
            del os.environ[name.upper() + "_DIR"], os.environ[name.upper() + "_CONFIG"]
            subprocess.run([ROOT / "start.sh", "--" + name, "--check"], cwd=self.root, check=True)
        for flags in (["--llama", "--strata"], ["--unknown"], ["--config"]):
            self.assertNotEqual(subprocess.run([ROOT / "start.sh", *flags, "--check"]).returncode, 0)

    def test_basalt_catalog(self):
        sample = (ROOT / "config/examples/basalt_config.json").read_text()
        (self.root / "basalt.json").write_text("// models\n" + sample.replace("Flash-Next", "Q//FN"))
        router = self.router("basalt")
        self.assertEqual(router.aliases, ["Q//FN", "observer"])
        with patch.dict(os.environ, BASALT_CUDA_VISIBLE_DEVICES="GPU-a,GPU-b"):
            self.assertEqual(router.environment()["CUDA_VISIBLE_DEVICES"], "GPU-a,GPU-b")

    def test_stuck_slot(self):
        router = self.router("basalt")
        router.start()
        with patch.object(router.http, "get") as get:
            get.return_value.json.return_value = [{"id": 0, "is_processing": True}]
            self.assertFalse(router.wait_drained(0.1))
            get.return_value.json.return_value = [{"id": 0, "is_processing": False}]
            self.assertTrue(router.wait_drained(0.1))

    def test_bad_alias(self):
        (self.root / "basalt.json").write_text('{"version":2,"models":[{"alias":"a","model":"a"}]}')
        with self.assertRaisesRegex(ValueError, "observer"):
            self.router("basalt")
        (self.root / "strata.json").write_text('{"profiles":{"observer":"a","observer":"b"}}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.router("strata")
