import json
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from swarm.agent_config import AgentConfig, WorkerSpec
from swarm.agent_orchestrator import WorkerPool, worker_control_tools
from swarm.agent_protocol import assignment
from swarm.worker_types import (EXPLORER, FORKED, STANDARD, SwarmAdmissionError, context_size_for, normalize_worker_type,
                          slot_context_size, validate_parent_messages)


class WorkerTypeTests(unittest.TestCase):
    def test_schema_and_defaults(self):
        config = AgentConfig(workers=(WorkerSpec(1), WorkerSpec(2, 131072)))
        schemas = {item["function"]["name"]: item for item in worker_control_tools(config)}
        for name in ("delegate_worker", "delegate_workers"):
            properties = schemas[name]["function"]["parameters"]["properties"]
            self.assertEqual(properties["worker_type"]["enum"], ["standard", "forked", "explorer"])
            self.assertEqual(properties["worker_type"]["default"], "standard")
        batch = schemas["delegate_workers"]["function"]["parameters"]["properties"]["assignments"]["items"]
        self.assertIn("worker_type", batch["properties"])
        self.assertNotIn("default", batch["properties"]["worker_type"])
        self.assertIn("inherits the batch worker_type", batch["properties"]["worker_type"]["description"])
        self.assertIn("explorer1 or explorer2", batch["properties"]["worker_id"]["description"])
        self.assertEqual(normalize_worker_type(None), STANDARD)
        self.assertEqual(context_size_for(STANDARD), 65536)
        self.assertEqual(context_size_for(EXPLORER), 65536)
        self.assertEqual(context_size_for(FORKED), 131072)
        with self.assertRaises(ValueError):
            normalize_worker_type("fork")

    def test_parent_snapshot_is_copied_and_validated(self):
        source = [{"role": "user", "content": "parent"}]
        copied = validate_parent_messages(source)
        copied[0]["content"] = "changed"
        self.assertEqual(source[0]["content"], "parent")
        with self.assertRaises(ValueError):
            validate_parent_messages([])
        with self.assertRaises(ValueError):
            validate_parent_messages([{"role": "invalid", "content": "x"}])

    def pool(self, capacities):
        pool = WorkerPool.__new__(WorkerPool)
        pool.config = SimpleNamespace(max_iterations=4, default_iterations=2, max_agents=4, max_transcript_bytes=16_000_000, max_tokens=-1,
            orchestrator=SimpleNamespace(max_tasks=20))
        pool.tasks, pool.task_sequence = {}, 0
        pool.cancel = Mock()
        pool.cancel.is_set.return_value = False
        pool._harvest = Mock()
        pool._capture_candidate = Mock(return_value=(None, {}))
        pool.chat = Mock()
        pool.slots = {f"worker{i+1}": {"task_id": None, "unavailable": False,
            "client": SimpleNamespace(spec=SimpleNamespace(slot=i+1, context_size=size))}
            for i, size in enumerate(capacities)}
        pool.sessions = SimpleNamespace()
        @contextmanager
        def reserve(slot, cancel):
            yield Mock()
        pool.sessions.reserve = reserve
        pool._schedule = Mock(side_effect=lambda submit, snapshot, task_id, worker_id, slot, task, source, prior, runtime_options=None: {
            "task_id": task_id, "worker_id": worker_id, "worker_type": runtime_options["worker_type"],
            "context_size": runtime_options["context_size"]})
        return pool

    def test_standard_and_forked_slot_selection(self):
        pool = self.pool([65536, 131072])
        pool.assistant_messages = [{"role": "user", "content": "main"}]
        result = pool._dispatch_group([{"assignment": {"task": "x", "iterations": 1},
            "worker_type": "forked"}], "")
        self.assertEqual(result["accepted"][0]["worker_id"], "worker2")
        self.assertEqual(result["accepted"][0]["context_size"], 131072)
        pool = self.pool([65536])
        pool.assistant_messages = [{"role": "user", "content": "main"}]
        with self.assertRaisesRegex(ValueError, "131072"):
            pool._dispatch_group([{"assignment": {"task": "x", "iterations": 1},
                "worker_type": "forked"}], "")
        pool = self.pool([65536])
        pool.assistant_messages = [{"role": "user", "content": "main"}]
        result = pool._dispatch_group([{"assignment": {"task": "x", "iterations": 1}}], "")
        self.assertEqual(result["accepted"][0]["worker_type"], "standard")

    def test_mixed_batch_preserves_request_order_and_large_slots(self):
        pool = self.pool([65536, 131072, 65536])
        pool.assistant_messages = [{"role": "user", "content": "main"}]
        requests = [
            {"assignment": {"task": "standard", "iterations": 1}},
            {"assignment": {"task": "forked", "iterations": 1}, "worker_type": "forked"},
            {"assignment": {"task": "standard2", "iterations": 1}},
        ]
        result = pool._dispatch_group(requests, "")
        self.assertEqual([x["worker_id"] for x in result["accepted"]], ["worker1", "worker2", "worker3"])
        self.assertEqual([x["worker_type"] for x in result["accepted"]], ["standard", "forked", "standard"])
        self.assertEqual(pool._schedule.call_args_list[1].kwargs["runtime_options"]["parent_messages"],
                         [{"role": "user", "content": "main"}])

    def test_forked_requires_backend_snapshot(self):
        pool = self.pool([131072])
        pool.assistant_messages = []
        with self.assertRaisesRegex(ValueError, "snapshot"):
            pool._dispatch_group([{"assignment": {"task": "x", "iterations": 1},
                "worker_type": "forked"}], "")
        pool._capture_candidate.assert_not_called()


    def test_fork_context_overflow_rejected_before_any_gpu_setup(self):
        pool = self.pool([65536, 131072])
        pool._gpu_stack = Mock()
        pool._ensure_gpu_workers = Mock()
        pool.assistant_messages = [{"role": "user", "content": "A" * 1_000_000}]
        fork = {"assignment": {"task": "Continue", "iterations": 1}, "worker_type": FORKED}
        standard = dict(fork, worker_type=STANDARD)
        with self.assertRaises(SwarmAdmissionError) as error:
            pool._dispatch_group([standard, fork], "")
        payload = error.exception.payload
        self.assertEqual(payload["error"], "fork_context_capacity_exceeded")
        self.assertEqual(payload["status"], "not_started")
        self.assertEqual(payload["assignment_index"], 1)
        self.assertEqual(payload["suggested_worker_type"], STANDARD)
        self.assertEqual(payload["worker_context_capacity"], 131072)
        self.assertGreater(payload["required_tokens"], 131072)
        self.assertEqual(payload["generation_reserve"], 4096)
        pool._ensure_gpu_workers.assert_not_called()
        pool._capture_candidate.assert_not_called()
        pool._schedule.assert_not_called()
        self.assertEqual(pool.task_sequence, 0)
        self.assertEqual(len(pool.assistant_messages[0]["content"]), 1_000_000)
        pool._gpu_stack = None
        self.assertEqual(pool._dispatch_group([standard], "")["accepted"][0]["worker_type"], STANDARD)

    def test_near_capacity_includes_generation_margin_and_worker_payload(self):
        pool = self.pool([131072])
        task = assignment({"task": "Continue", "iterations": 1}, 4, 2)
        parent = [{"role": "user", "content": "main"}]
        pool.config.max_tokens = 8192
        with patch("swarm.agent_orchestrator.estimate_prompt_tokens", return_value=121856) as estimator:
            pool._check_fork_admission(task, parent, "shared briefing")
            messages, tools = estimator.call_args.args
            self.assertTrue(tools)
            self.assertIn(parent[0], messages)
            self.assertIn({"role": "user", "content": "Continue"}, messages)
            self.assertTrue(any("shared briefing" in m["content"] for m in messages))
        with patch("swarm.agent_orchestrator.estimate_prompt_tokens", return_value=121857):
            with self.assertRaises(SwarmAdmissionError) as error:
                pool._check_fork_admission(task, parent, "")
        self.assertEqual(error.exception.payload["required_tokens"], 131073)
        self.assertEqual(error.exception.payload["generation_reserve"], 8192)
        self.assertEqual(error.exception.payload["admission_margin"], 1024)

    def test_fork_transcript_byte_limit_rejected(self):
        pool = self.pool([131072])
        pool.config.max_transcript_bytes = 100
        pool.assistant_messages = [{"role": "user", "content": "small history"}]
        with self.assertRaises(SwarmAdmissionError) as error:
            pool._dispatch_group([{"assignment": {"task": "Continue", "iterations": 1},
                                   "worker_type": FORKED}], "")
        self.assertEqual(error.exception.payload["error"], "fork_transcript_limit")
        pool._capture_candidate.assert_not_called()
        pool._schedule.assert_not_called()

    def test_forked_worker_receives_parent_snapshot_and_budget(self):
        pool = WorkerPool(AgentConfig.load(), Mock())
        pool.chat = Mock()
        pool.chat.receive.return_value = {}
        task = assignment({"task": "Inspect", "iterations": 1}, 4, 2)
        client, progress, workspaces = Mock(), Mock(), Mock()
        client.spec.slot = 2
        client.spec.context_size = 131072
        progress.snapshot.return_value = {}
        calls = []
        def complete(messages, tools, *args, **kwargs):
            calls.append((messages, kwargs))
            return {"role": "assistant", "tool_calls": [{"id": "done", "function": {
                "name": "finish_task", "arguments": json.dumps({
                    "status": "completed", "result": "ok", "artifacts": [],
                    "blockers": [], "next_step": ""})}}]}, "tool_calls"
        client.complete.side_effect = complete
        parent = [{"role": "user", "content": "main history"}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                "sandbox.tools": SimpleNamespace(SANDBOX_EXEC_SCHEMA={"function": {"name": "sandbox_exec"}}),
                "sandbox.package_requests": SimpleNamespace(REQUEST_PACKAGE_SCHEMA={"function": {"name": "request_package"}})}):
            result = pool._run_worker(Mock(), threading.Event(), workspaces, "agent1", task,
                SimpleNamespace(id="session"), Path(directory), client, progress,
                {"worker_type": "forked", "context_size": 131072, "parent_messages": parent})
        self.assertEqual(result["status"], "completed", result)
        messages, options = calls[0]
        self.assertIn({"role": "user", "content": "main history"}, messages)
        self.assertEqual(options["context_size"], 131072)
        self.assertEqual(result["context_inheritance"], "main_message_snapshot")
        self.assertFalse(result["native_kv_sharing"])

    def test_shipped_config_has_standard_and_forked_capacities(self):
        config = AgentConfig.load()
        sizes = [worker.context_size for worker in config.workers]
        self.assertEqual(sizes.count(65536), 4)
        self.assertEqual(sizes.count(131072), 4)
        self.assertEqual(config.max_agents, 8)
        self.assertEqual(len(config.workers), 8)
        self.assertEqual(config.shared_model.slots, 9)

    def test_eight_slots_support_parallel_standard_and_forked(self):
        pool = self.pool([65536] * 4 + [131072] * 4)
        pool.assistant_messages = [{"role": "user", "content": "main"}]
        requests = ([{"assignment": {"task": f"std{i}", "iterations": 1}} for i in range(4)]
                    + [{"assignment": {"task": f"fork{i}", "iterations": 1},
                        "worker_type": "forked"} for i in range(4)])
        result = pool._dispatch_group(requests, "")
        self.assertEqual(len(result["accepted"]), 8)
        self.assertEqual([x["worker_type"] for x in result["accepted"]],
                         ["standard"] * 4 + ["forked"] * 4)
        self.assertEqual([x["context_size"] for x in result["accepted"]],
                         [65536] * 4 + [131072] * 4)


if __name__ == "__main__":
    unittest.main()
