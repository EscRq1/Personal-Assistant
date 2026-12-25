import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from swarm.agent_config import AgentConfig
from swarm.agent_orchestrator import WorkerPool
from swarm.agent_protocol import assignment
from swarm.live_swarm import live_tools, CONTROL_NAMES
from swarm.worker_chat import WorkerChat


class ChatTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.chat = WorkerChat()
        self.chat.journal = self.root
        self.chat.register({"agent1": "API", "agent2": "Tests", "agent3": "Docs"}, "Use JSON")

    def ask(self, sender="agent1"):
        return self.chat.call(sender, "ask_worker", {"task_id": "agent2", "question": "Which key?"})

    def test_thread_and_visibility(self):
        self.assertIn("worker_messages", CONTROL_NAMES)
        self.assertIn("worker_messages", [t["function"]["name"] for t in live_tools()])
        self.assertEqual(self.chat.receive("agent1")["shared_context"], "Use JSON")
        self.assertEqual(self.chat.receive("agent1"), {})
        self.ask()
        self.assertNotIn("messages", self.chat.receive("agent3"))
        question = self.chat.receive("agent2")["messages"][0]
        self.assertEqual(question["text"], "Which key?")
        self.assertEqual(self.chat.receive("agent2"), {})
        args = {"question_id": question["id"], "answer": "user_id"}
        with self.assertRaises(ValueError):
            self.chat.call("agent3", "reply_worker", args)
        self.chat.call("agent2", "reply_worker", args)
        with self.assertRaises(ValueError):
            self.chat.call("agent2", "reply_worker", args)
        self.assertEqual(self.chat.receive("agent1")["messages"][0]["reply_to"], 1)
        self.assertEqual(self.chat.read({"task_id": "agent3"})["messages"], [])
        log = json.loads((self.root/"peer_messages.json").read_text())
        self.assertEqual(self.chat.read({})["messages"], log)
        self.assertNotIn("user_id", str(self.chat.summary()))

    def test_lifecycle_and_bounds(self):
        self.ask()
        self.chat.close("agent2")
        self.chat.register({"agent4": "Rewrite"}, "New brief")
        self.assertEqual(self.chat.summary()["undelivered"], 1)
        self.assertNotIn("messages", self.chat.receive("agent4"))
        self.assertNotIn("New brief", str(self.chat.receive("agent1")))
        self.assertEqual(self.chat.call("agent1", "peer_assignment", {"task_id": "agent4"})["task"], "Rewrite")
        for target in ("agent2", "agent1", "worker1"):
            with self.assertRaises(ValueError):
                self.chat.call("agent1", "ask_worker", {"task_id": target, "question": "hello"})
        for text in ("", "x"*641):
            with self.assertRaises(ValueError):
                self.chat.call("agent1", "ask_worker", {"task_id": "agent4", "question": text})
        with self.assertRaises(ValueError):
            self.chat.call("agent1","ask_worker",{"from":"agent3","task_id":"agent4","question":"x"})

    def test_concurrent_limits_and_paging(self):
        def send(_):
            try:
                return self.ask()["id"]
            except ValueError:
                return None
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(sorted(filter(None, pool.map(send, range(12)))), [1,2,3,4])
            self.chat.receive("agent2")
            self.assertEqual(sorted(filter(None, pool.map(send, range(12)))), [5,6,7,8])
        self.chat.receive("agent2")
        with self.assertRaises(ValueError):
            self.ask()
        first = self.chat.read({})
        self.assertEqual(first["next_after"], 6)
        self.assertEqual(len(self.chat.read({"after": 6})["messages"]), 2)

    def test_real_worker_loop(self):
        p = WorkerPool(AgentConfig.load(), Mock())
        p.chat, p._notify = self.chat, Mock()
        task = assignment({"task": "Tests", "iterations": 3}, 4, 2)
        self.ask()
        client, progress, workspaces = Mock(), Mock(), Mock()
        client.spec.slot = 2
        progress.snapshot.return_value = {}
        requests = []
        def complete(messages, tools, *args, **kwargs):
            requests.append(messages)
            self.assertIn("reply_worker", [s["function"]["name"] for s in tools])
            if len(requests) == 1:
                key, body = "reply_worker", {"question_id": 1, "answer": "user_id"}
            else:
                key, body = "finish_task", dict(status="completed",result="ok",artifacts=[],blockers=[],next_step="")
            return {"role":"assistant","tool_calls":[{"id":str(len(requests)),"function":{
                "name":key,"arguments":json.dumps(body)}}]}, "tool_calls"
        client.complete.side_effect = complete
        with patch.dict(sys.modules, {"sandbox.tools": SimpleNamespace(SANDBOX_EXEC_SCHEMA={"function":{"name":"sandbox_exec"}}),
                "sandbox.package_requests": SimpleNamespace(REQUEST_PACKAGE_SCHEMA={"function":{"name":"request_package"}})}):
            result = p._run_worker(Mock(),threading.Event(),workspaces,"agent2",task,
                                   SimpleNamespace(id="session"), self.root,client,progress)
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(str(requests[1]).count("Which key?"), 1)
        self.assertIn("Use JSON", str(requests[0]))
        self.assertEqual(self.chat.receive("agent1")["messages"][0]["text"], "user_id")
