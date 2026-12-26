import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from swarm.agent_config import AgentConfig, ExplorerConfig, WorkerSpec
from swarm.agent_protocol import assignment
from swarm.agent_orchestrator import WorkerPool
from swarm.agent_runtime import ProgressReporter
from swarm.explorer_runtime import run_explorer, validate_report, retrieve
from resources.explorer_service import ExplorerService, server_command

QUOTE = "The installed version is 1.7B."
SOURCE = {"kind": "web", "url": "https://example.org", "text": QUOTE}
REPORT = {"status": "completed", "summary": "Version verified.",
          "facts": [{"question_id": "q1", "finding": "Version 1.7B", "evidence_id": "e1", "quote": QUOTE}],
          "unanswered": {}}


def call(name, args):
    return {"content": None, "tool_calls": [{"id": "id", "function": {"name": name, "arguments": json.dumps(args)}}]}


class ExplorerTests(unittest.TestCase):
    def test_config_cpu_command(self):
        cfg = AgentConfig.load()
        self.assertEqual((cfg.explorers.slots, cfg.explorers.context_size, cfg.shared_model.slots), (4, 32768, 9))
        command = server_command(cfg.explorers, "llama-server", "lfm.gguf")
        self.assertEqual(command[command.index("-c") + 1], "131072")
        self.assertEqual(command[command.index("-np") + 1], "4")
        self.assertEqual(command[command.index("-ngl") + 1], "0")
        for invalid in ({"slots": 5}, {"context_size": 131072}, {"port": -1}):
            with self.assertRaises(ValueError):
                ExplorerConfig.load(invalid)

    def test_acceptance_rejects_fake_quote_and_missing_questions(self):
        self.assertEqual(validate_report(REPORT, {"q1": "Version?"}, {"e1": SOURCE})["verification_status"], "passed")
        for bad in (dict(REPORT, facts=[dict(REPORT["facts"][0], quote="Fabricated evidence")]),
                    dict(REPORT, facts=[dict(REPORT["facts"][0], evidence_id="fake")]),
                    dict(REPORT, facts=[])):
            with self.assertRaises(ValueError):
                validate_report(bad, {"q1": "Version?"}, {"e1": SOURCE})
        with self.assertRaises(ValueError):
            validate_report(REPORT, {"q1": "Version?", "q2": "Other?"}, {"e1": SOURCE})
        partial = dict(REPORT, status="partial", unanswered={"q2": "No result"})
        self.assertEqual(validate_report(partial, {"q1": "Version?", "q2": "Other?"}, {"e1": SOURCE})["status"], "partial")

    def test_runtime_last_call_and_acceptance_repair(self):
        cfg = ExplorerConfig(max_tool_calls=1, max_iterations=4)
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version", "iterations": 3, "research_questions": ["Version?"]}, 4, 3)
        client = Mock()
        client.complete.side_effect = [call("web_call", {"request": "version"}),
            call("finish_exploration", dict(REPORT, facts=[dict(REPORT["facts"][0], evidence_id="bogus")])),
            call("finish_exploration", REPORT)]
        progress = ProgressReporter(ctx, "batch")
        with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve", return_value=[SOURCE]) as lookup:
            result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task, Path(directory), client, progress, cfg)
            self.assertEqual(result["status"], "completed", result)
            self.assertEqual(result["budget"]["tool_calls_used"], 1)
            self.assertEqual(json.loads((Path(directory)/"evidence.json").read_text())["e1"], SOURCE)
            self.assertTrue((Path(directory)/"acceptance.json").exists())
            lookup.assert_called_once()
        for args in client.complete.call_args_list:
            self.assertEqual({t["function"]["name"] for t in args.args[1]},
                             {"web_call", "memory_call", "finish_exploration"})

    def test_permission_denial_before_retrieval(self):
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=False, memory_access=False)
        with self.assertRaisesRegex(ValueError, "access unavailable"):
            retrieve(Mock(), ctx, ctx.cancel_event, "web_call", "query")
        with self.assertRaisesRegex(ValueError, "access unavailable"):
            retrieve(Mock(), ctx, ctx.cancel_event, "memory_call", "query")

    def test_cpu_slot_probe_rejects_wrong_capacity(self):
        service = ExplorerService()
        cfg = ExplorerConfig()
        rows = [{"id": i, "n_ctx": 32768, "is_processing": False} for i in range(4)]
        service._get = Mock(side_effect=[rows, {"data": [{"id": cfg.model_alias}]}])
        self.assertEqual(service._probe(cfg), rows)
        service._get = Mock(return_value=[dict(r, n_ctx=8192) for r in rows])
        with self.assertRaisesRegex(RuntimeError, "32768"):
            service._probe(cfg)

    def test_four_concurrent_explorers_no_gpu_lease_or_snapshots(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        pool = WorkerPool(AgentConfig(workers=(WorkerSpec(1), WorkerSpec(2, 131072))), Mock())
        pool.ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=True)
        pool.cancel = pool.ctx.cancel_event
        pool.workspaces = SimpleNamespace(root=root)
        pool.controller = Mock()
        pool._notify = Mock()
        pool._checkpoint_board = Mock()
        pool._supervision_lock = threading.RLock()
        pool._watched_tasks, pool.tasks = {}, {}
        pool._completed_durations = []
        pool._closing = False
        pool.task_sequence = 0
        pool.sessions = None
        pool._gpu_stack = Mock()
        pool._capture_candidate = Mock()
        pool.progress = ProgressReporter(pool.ctx, "batch")
        pool.explorer_pool = ThreadPoolExecutor(4)
        self.addCleanup(pool.explorer_pool.shutdown)
        gate = threading.Event()
        self.addCleanup(gate.set)
        entered = threading.Barrier(5)
        def complete(messages, tools, cancel):
            if not any(m["role"] == "tool" for m in messages):
                entered.wait(timeout=5)
                gate.wait(5)
                return call("web_call", {"request": "version"})
            return call("finish_exploration", REPORT)
        pool.slots = {f"explorer{i+1}": {"worker_type": "explorer", "task_id": None,
            "client": SimpleNamespace(spec=SimpleNamespace(slot=i, context_size=32768), complete=complete)}
            for i in range(4)}
        job = {"task": "Find version", "iterations": 2, "research_questions": ["Version?"]}
        with patch("swarm.explorer_runtime.retrieve", return_value=[SOURCE]):
            outcome = pool._dispatch_many({"worker_type": "explorer", "assignments": [job]*4})
            self.assertEqual(len(outcome["accepted"]), 4)
            entered.wait(timeout=5)
            with self.assertRaises(ValueError):
                pool._dispatch({"worker_type": "explorer", "assignment": job})
            gate.set()
            for item in pool.tasks.values():
                self.assertEqual(item["future"].result(timeout=5)["status"], "completed")
            pool._harvest()
            inspected = pool._inspect({"task_id": "agent1"})
            self.assertEqual(inspected["result"]["status"], "completed")
            self.assertEqual(inspected["files"], [])
            with self.assertRaisesRegex(ValueError, "no workspace"):
                pool._inspect({"task_id": "agent1", "path": "file"})
            pool._capture_candidate.assert_not_called()
            pool.resources.shared_agent_batch.assert_not_called()
            with self.assertRaisesRegex(ValueError, "no workspace changes"):
                pool._collect({"task_id": "agent1", "action": "integrate"})
            result = pool._collect_many({"task_ids": ["agent1","agent2","agent3","agent4"], "action": "reference", "reason": "Research"})
            self.assertEqual(len(result["results"]), 4)
            for entry in result["results"]:
                self.assertEqual(entry["report"]["facts"][0]["source"]["url"], SOURCE["url"])
            self.assertTrue(all(s["task_id"] is None for s in pool.slots.values()))

    def test_memory_reuses_cpu_retrieval_and_not_observer(self):
        controller = Mock()
        controller.memmgr.retrieval.explicit.return_value = {
            "knowledge": [{"id": "fact1", "text": "Stored project fact"}],
            "memories": [{"turn_id": "turn2", "chat_id": "chat1", "text": "Historical evidence"}]}
        ctx = SimpleNamespace(cancel_event=threading.Event(), memory_access=True)
        records = retrieve(controller, ctx, ctx.cancel_event, "memory_call", "project")
        self.assertEqual([r["source_id"] for r in records], ["fact1", "turn2"])
        self.assertEqual([r["kind"] for r in records], ["graph", "memory"])
        self.assertEqual(controller.memmgr.retrieval.explicit.call_args.kwargs["max_memory_tokens"], 1800)
        controller.resources.assert_not_called()

    def test_mixed_dispatch_keeps_cpu_and_gpu_reservations_separate(self):
        pool = WorkerPool(AgentConfig(workers=(WorkerSpec(1),)), Mock())
        pool.ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True)
        pool.cancel = pool.ctx.cancel_event
        pool.tasks, pool.task_sequence = {}, 0
        pool.slots = {"explorer1": {"worker_type": "explorer", "task_id": None,
            "client": SimpleNamespace(spec=SimpleNamespace(slot=0, context_size=32768))}}
        sessions = Mock()
        @contextmanager
        def gpu_lease():
            yield "gpu-lease"
        sessions.reserve = Mock(return_value=gpu_lease())
        pool.sessions = None
        pool._gpu_stack = Mock()
        def attach_gpu():
            pool.sessions = sessions
            pool.slots.update(worker1={"task_id": None, "client": SimpleNamespace(spec=WorkerSpec(1))})
        pool._ensure_gpu_workers = Mock(side_effect=attach_gpu)
        pool._capture_candidate = Mock(return_value="candidate")
        pool._schedule = Mock(side_effect=lambda submit, snapshot, task_id, worker_id, *args, **kw:
            {"worker_id": worker_id, "worker_type": kw["runtime_options"]["worker_type"], "lease": submit})
        pool.assistant_messages = []
        res = pool._dispatch_many({"assignments": [
            {"worker_type": "explorer", "task": "Research", "iterations": 2},
            {"worker_type": "standard", "task": "Implement", "iterations": 2}]})
        self.assertEqual([r["worker_id"] for r in res["accepted"]], ["explorer1", "worker1"])
        self.assertEqual([r["lease"] for r in res["accepted"]], [None, "gpu-lease"])
        pool.sessions.reserve.assert_called_once_with(1, pool.cancel)
        pool._capture_candidate.assert_called_once()

    def test_interrupt_explorer_sets_child_cancel(self):
        from concurrent.futures import Future
        pool = WorkerPool(AgentConfig(workers=(WorkerSpec(1),)), Mock())
        pool.tasks = {"agent1": {"worker_type": "explorer", "cancel": threading.Event(),
            "worker_id": "explorer1", "future": Future(), "result": None}}
        pool.slots = {"explorer1": {"client": Mock(), "task_id": "agent1"}}
        pool._harvest, pool._checkpoint_board = Mock(), Mock()
        pool._supervision_lock = threading.RLock()
        with patch("swarm.agent_orchestrator.wait"):
            result = pool._interrupt({"task_id": "agent1", "reason": "Stop test"})
        self.assertTrue(result["pending"])
        self.assertTrue(pool.tasks["agent1"]["cancel"].is_set())
        self.assertEqual(pool.tasks["agent1"]["interrupt_reason"], "Stop test")

    def test_template_token_budget_and_slot_payload(self):
        service = ExplorerService()
        cfg = ExplorerConfig()
        service.ensure = Mock()
        service._probe = Mock(return_value=[{"id": i, "is_processing": False} for i in range(4)])
        messages = [{"role": "user", "content": "Research"}]
        tools = []
        session = Mock()
        rendered, tokenized, completion = Mock(), Mock(), Mock()
        rendered.json.return_value = {"prompt": "rendered"}
        tokenized.json.return_value = {"tokens": [1, 2]}
        completion.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        session.post.side_effect = [rendered, tokenized, completion]
        with patch("requests.Session") as factory:
            factory.return_value.__enter__.return_value = session
            result = service.complete(cfg, 2, messages, tools, threading.Event())
            self.assertEqual(result["content"], "ok")
            self.assertEqual(session.post.call_args.kwargs["json"]["id_slot"], 2)
            tokenized.json.return_value = {"tokens": [0]*32768}
            session.post.side_effect = [rendered, tokenized]
            with self.assertRaisesRegex(ValueError, "exceeds 32K"):
                service.complete(cfg, 2, messages, tools, threading.Event())

    def test_memory_does_not_trigger_gpu_drain(self):
        source = (Path(__file__).resolve().parents[1] / "assistant/src/assistant.py").read_text()
        fragment = source.split("drain_evidence = None", 1)[1].split("results = await", 1)[0]
        self.assertIn('== "web_call"', fragment)
        self.assertNotIn('"memory_call"', fragment)


if __name__ == "__main__":
    unittest.main()
