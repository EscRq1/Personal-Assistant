import sys
import threading
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from swarm.agent_config import AgentConfig
from swarm.agent_orchestrator import WorkerPool
from swarm.live_swarm import live_tools, CONTROL_NAMES
from swarm.swarm_sessions import Sessions


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        pool = self.worker = WorkerPool(AgentConfig.load(), Mock())
        pool.cancel = threading.Event()
        pool.sessions = Sessions(None)
        pool.sessions.capacity = 4
        pool.slots = {f"worker{i}": {"client": SimpleNamespace(spec=SimpleNamespace(slot=i)),
                                     "task_id": None} for i in range(1, 4)}
        pool.task_sequence = 0
        pool.tasks, pool._watched_tasks = {}, {}
        pool._supervision_lock = threading.RLock()
        pool._harvest = Mock()
        pool._notify = Mock()
        pool._capture_candidate = Mock(return_value=(root, {}))
        pool.progress, pool.ctx = Mock(), Mock()
        pool.pool = ThreadPoolExecutor(3)
        self.addCleanup(pool.pool.shutdown)
        self.gate = threading.Event()
        self.addCleanup(self.gate.set)
        pool._run_worker = lambda *args: self.gate.wait(5)
        def fork(name, resume, source, source_manifest):
            journal = root / name
            journal.mkdir()
            return Mock(), journal
        pool.workspaces = SimpleNamespace(fork=Mock(side_effect=fork), baselines={})
        self.job = {"task": "Write tests", "iterations": 4}

    def test_batch(self):
        p = self.worker
        self.assertIn("delegate_workers", CONTROL_NAMES)
        self.assertIn("delegate_workers", [s["function"]["name"] for s in live_tools()])
        result = p._dispatch_many({"shared_context": "Use v2", "assignments": [
            self.job, dict(self.job, worker_id="worker1"), self.job]})
        first = p.chat.receive("agent1")
        self.assertEqual(first["shared_context"], "Use v2")
        self.assertEqual(set(first["active_peers"]), {"agent2", "agent3"})
        self.assertEqual([a["worker_id"] for a in result["accepted"]], ["worker2","worker1","worker3"])
        self.assertEqual(p.sessions.status()["leased_workers"], [1,2,3])
        p._capture_candidate.assert_called_once()
        self.assertEqual(p.workspaces.fork.call_count, 3)
        for call in p.workspaces.fork.call_args_list:
            self.assertIs(call.kwargs["source_manifest"], p._capture_candidate.return_value[1])
        self.gate.set()
        for entry in p.tasks.values():
            self.assertTrue(entry["future"].result())
        self.assertEqual(p.sessions.status()["leased_workers"], [])

    def test_preflight(self):
        p = self.worker
        named = dict(self.job, worker_id="worker1")
        for items in ([], [self.job] * 4, [named, named], [self.job, dict(self.job, iterations=0)]):
            with self.assertRaises(ValueError):
                p._dispatch_many({"assignments": items})
        p.sessions._admit = Mock(side_effect=[None, ValueError("context")])
        with self.assertRaises(ValueError):
            p._dispatch_many({"assignments": [self.job, self.job]})
        self.assertFalse(p.sessions.active)
        self.assertFalse(p.tasks)
        p._capture_candidate.assert_not_called()

    def test_partial_failure(self):
        p = self.worker
        fork = p.workspaces.fork.side_effect
        def fail_second(name, resume, source, source_manifest):
            if name == "agent2":
                raise OSError("out of disk space")
            return fork(name, resume, source, source_manifest)
        p.workspaces.fork.side_effect = fail_second
        result = p._dispatch_many({"assignments": [self.job] * 3})
        self.assertEqual(result["unstarted_indices"], [1,2])
        self.assertEqual(p.chat.receive("agent1")["active_peers"], {})
        self.assertEqual(result["accepted"][0]["task_id"], "agent1")
        self.assertEqual(p.sessions.status()["leased_workers"], [1])

    def test_context_validation(self):
        p = self.worker
        for invalid in (12, "x" * 6001):
            with self.assertRaises(ValueError):
                p._dispatch_many({"assignments": [self.job], "shared_context": invalid})
        self.assertFalse(p.sessions.active)
        p._capture_candidate.assert_not_called()
        p._dispatch({"assignment": self.job, "shared_context": "One task only"})
        self.assertEqual(p.chat.receive("agent1")["shared_context"], "One task only")

    def test_collect_workers(self):
        p = self.worker
        self.assertIn("collect_workers", CONTROL_NAMES)
        schemas = {item["function"]["name"]: item["function"] for item in live_tools()}
        self.assertIn("collect_workers", schemas)
        self.assertEqual(schemas["collect_workers"]["parameters"]["required"], ["task_ids", "action"])
        p._collect = Mock(side_effect=[{"reviewed": True}, {"reviewed": True}])
        result = p._collect_many({"task_ids": ["agent1", "agent2"], "action": "reference", "reason": "Useful findings"})
        self.assertEqual([item["task_id"] for item in result["results"]], ["agent1", "agent2"])
        self.assertEqual(p._collect.call_count, 2)
        for invalid in ([], ["agent1", "agent1"], "agent1", ["agent1", 2]):
            with self.assertRaises(ValueError):
                p._collect_many({"task_ids": invalid, "action": "reference", "reason": "Test"})
        p._collect = Mock(side_effect=[ValueError("bad snapshot"), {"reviewed": True}])
        result = p._collect_many({"task_ids": ["agent1", "agent2", "agent3"], "action": "integrate"})
        self.assertIn("error", result["results"][0])
        self.assertTrue(result["results"][1]["skipped"])
        self.assertTrue(result["results"][2]["skipped"])
        self.assertEqual(p._collect.call_count, 1)

    def test_single_and_cancel(self):
        p = self.worker
        self.assertTrue(p._dispatch({"assignment": self.job})["accepted"])
        p.cancel.set()
        with self.assertRaises(InterruptedError):
            p._dispatch_many({"assignments": [self.job]})
        self.assertEqual(len(p.tasks), 1)
