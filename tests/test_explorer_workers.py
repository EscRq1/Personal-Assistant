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
from swarm.explorer_runtime import (run_explorer, validate_report, retrieve, index_evidence,
                                  evidence_record, ReportValidationError, MAX_PASSAGE_CHARS,
                                  task_tools, TOOLS, MAX_SOURCE_CHARS, resolve_passage)
from resources.explorer_service import ExplorerService, ExplorerGenerationLimit, server_command

QUOTE = "The installed version is 1.7B."
SOURCE = {"kind": "web", "url": "https://example.org", "text": QUOTE}
REPORT = {"status": "completed", "summary": "Version verified.",
          "facts": [{"question_id": "q1", "finding": "Version 1.7B", "evidence_id": "e1", "passage_id": "e1:p1"}],
          "unanswered": {}}


def call(name, args):
    return {"content": None, "tool_calls": [{"id": "id", "function": {"name": name, "arguments": json.dumps(args)}}]}


class ExplorerTests(unittest.TestCase):
    def test_config_cpu_command(self):
        cfg = AgentConfig.load()
        self.assertEqual((cfg.explorers.slots, cfg.explorers.context_size, cfg.shared_model.slots), (2, 65536, 9))
        command = server_command(cfg.explorers, "llama-server", "lfm.gguf")
        self.assertEqual(command[command.index("-c") + 1], "131072")
        self.assertEqual(command[command.index("-np") + 1], "2")
        self.assertEqual(command[command.index("-ngl") + 1], "0")
        for invalid in ({"slots": 5}, {"context_size": 32768}, {"context_size": 131072}, {"port": -1}):
            with self.assertRaises(ValueError):
                ExplorerConfig.load(invalid)

    def test_acceptance_downgrades_bad_citations_and_derives_coverage(self):
        evidence = {"e1": index_evidence("e1", SOURCE)}
        questions = {"q1": "Version?"}
        self.assertEqual(validate_report(REPORT, questions, evidence)["verification_status"], "passed")
        fact = REPORT["facts"][0]
        for pid in ("e2:p1", "", "e1:p9"):
            report = validate_report(dict(REPORT, facts=[dict(fact, passage_id=pid)]), questions, evidence)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["verification_status"], "partial")
            self.assertEqual(report["facts"][0]["citation_status"], "source_only")
            self.assertEqual(report["facts"][0]["quote"], "")
        report = validate_report(dict(REPORT, facts=[dict(fact, quote="Fabricated evidence")]), questions, evidence)
        self.assertEqual(report["facts"][0]["quote"], QUOTE)
        for ident in ("none", "fake", ""):
            report = validate_report(dict(REPORT, facts=[dict(fact, evidence_id=ident)]), questions, evidence)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["facts"], [])
            self.assertEqual(report["unverified_findings"][0]["citation_status"], "unverified")
            self.assertIn("q1", report["unanswered"])
        for facts in ([], None, ["malformed"]):
            self.assertEqual(validate_report(dict(REPORT, facts=facts), questions, evidence)["status"], "partial")
        report = validate_report(REPORT, {"q1": "Version?", "q2": "Other?"}, evidence)
        self.assertEqual(report["status"], "partial")
        self.assertIn("q2", report["unanswered"])
        self.assertEqual(report["summary_verification"], "not_verified")
        with self.assertRaises(ReportValidationError):
            validate_report({}, questions, evidence)

    def test_passage_ids_exact_offsets_and_compaction(self):
        original = "Alpha " * 180 + "\nUnicode evidence: café. " + "Z" * 730
        source = index_evidence("e7", {**SOURCE, "text": original})
        shown = evidence_record("e7", source)
        self.assertNotIn("text", shown)
        self.assertGreater(len(shown["passages"]), 2)
        self.assertEqual("".join(p["text"] for p in shown["passages"]), original)
        for passage, span in zip(shown["passages"], source["passages"]):
            self.assertEqual(passage["id"], span["id"])
            self.assertEqual(passage["text"], original[span["start"]:span["end"]])
            self.assertLessEqual(len(passage["text"]), MAX_PASSAGE_CHARS)
        compact = evidence_record("e7", source, max_chars=600)
        self.assertEqual(compact["passages"], shown["passages"][:len(compact["passages"])])
        chosen = shown["passages"][-1]
        report = dict(REPORT, facts=[dict(REPORT["facts"][0], evidence_id="e7", passage_id=chosen["id"])])
        resolved = validate_report(report, {"q1": "Version?"}, {"e7": source})
        self.assertEqual(resolved["facts"][0]["quote"], chosen["text"])

    def test_contiguous_ranges_exact_spans_and_canonical_deduplication(self):
        original = "A" * MAX_SOURCE_CHARS
        source = index_evidence("e11", {**SOURCE, "text": original})
        evidence = {"e11": source}
        questions = {"q1": "Version?"}
        fact = dict(REPORT["facts"][0], evidence_id="e11", passage_id="e11:p4-e11:p7")
        result = validate_report(dict(REPORT, facts=[fact]), questions, evidence)
        self.assertEqual(result["verification_status"], "passed")
        self.assertEqual(result["facts"][0]["quote"],
                         original[source["passages"][3]["start"]:source["passages"][6]["end"]])
        alternate = dict(fact, passage_id="e11:p4-p7")
        self.assertEqual(validate_report(dict(REPORT, facts=[alternate]), questions, evidence)["facts"], result["facts"])
        self.assertEqual(len(validate_report(dict(REPORT, facts=[fact, alternate]), questions, evidence)["facts"]), 1)
        full = resolve_passage("e11", "e11:p1-p7", source)
        self.assertEqual(full[1], original)
        for invalid in ("e11:p3-p1", "e11:p1-e9:p2", "e11:p2-p999",
                        "e11:p1,p3", "e11:p0-p1", "e9:p1-p2"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    resolve_passage("e11", invalid, source)
                report = validate_report(dict(REPORT, facts=[dict(fact, passage_id=invalid)]), questions, evidence)
                self.assertEqual(report["facts"][0]["citation_status"], "source_only")
                self.assertEqual(report["facts"][0]["quote"], "")
        with self.assertRaises(ValueError):
            resolve_passage("e11", "e11:p1-p7", {**source, "passages": [p for p in source["passages"] if p["id"] != "e11:p2"]})

    def test_task_question_schema_isolated_and_exact(self):
        one = task_tools({"q1": "First?"})
        two = task_tools({"q1": "First?", "q2": "Second?"})
        def props(schemas):
            return next(t["function"]["parameters"]["properties"] for t in schemas
                        if t["function"]["name"] == "finish_exploration")
        self.assertEqual(props(one)["facts"]["items"]["properties"]["question_id"]["enum"], ["q1"])
        self.assertEqual(props(two)["facts"]["items"]["properties"]["question_id"]["enum"], ["q1", "q2"])
        self.assertEqual(list(props(two)["unanswered"]["properties"]), ["q1", "q2"])
        self.assertFalse(props(two)["unanswered"]["additionalProperties"])
        self.assertNotIn("enum", props(TOOLS)["facts"]["items"]["properties"]["question_id"])
        evidence = {"e1": index_evidence("e1", SOURCE)}
        result = validate_report(dict(REPORT, facts=[dict(REPORT["facts"][0], question_id="pipeline_workflow")]),
                                 {"q1": "First?", "q2": "Second?"}, evidence)
        self.assertEqual(result["facts"], [])
        self.assertIsNone(result["unverified_findings"][0]["question_id"])
        result = validate_report(dict(REPORT, facts=[dict(REPORT["facts"][0], question_id=" FIRST? ")]),
                                 {"q1": "First?", "q2": "Second?"}, evidence)
        self.assertEqual(result["facts"][0]["question_id"], "q1")

    def test_invalid_passage_preserves_valid_findings(self):
        questions = {"q1": "Version?", "q2": "Backend?"}
        evidence = {"e1": index_evidence("e1", SOURCE),
                    "e2": index_evidence("e2", {**SOURCE, "text": "CUDA is a supported backend."})}
        second = {"question_id": "q2", "finding": "CUDA supported", "evidence_id": "e2", "passage_id": "e1:p1"}
        accepted = validate_report(dict(REPORT, facts=[REPORT["facts"][0], second]), questions, evidence)
        self.assertEqual(accepted["status"], "completed")
        self.assertEqual(accepted["verification_status"], "partial")
        self.assertEqual([f["quote"] for f in accepted["facts"]], [QUOTE, ""])
        self.assertEqual(accepted["facts"][1]["citation_status"], "source_only")
        self.assertEqual(accepted["acceptance_warnings"][0]["index"], 1)

    def test_runtime_accepts_mixed_reports_without_retries(self):
        cfg = ExplorerConfig(max_tool_calls=1)
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version and backend", "iterations": 4,
                           "research_questions": ["Version?", "Backend?"]}, 12, 4)
        rows = [SOURCE, {**SOURCE, "text": "CUDA is a supported backend."}]
        for ident in ("none", "e2"):
            client = Mock()
            second = {"question_id": "q2", "finding": "CUDA supported", "evidence_id": ident, "passage_id": "wrong"}
            first = dict(REPORT, facts=[REPORT["facts"][0], second])
            client.complete.side_effect = [call("web_call", {"request": "version and backend"}),
                                           call("finish_exploration", first)]
            with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve", return_value=rows) as lookup:
                result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task, Path(directory),
                                      client, ProgressReporter(ctx, "batch"), cfg)
                lookup.assert_called_once()
                self.assertEqual(result["budget"]["tool_calls_used"], 1)
                self.assertEqual(result["budget"]["report_attempts_used"], 1)
                self.assertTrue(result["report_history"][0]["accepted"])
                self.assertTrue(result["report_history"][0]["warnings"])
                self.assertEqual(result["facts"][0]["quote"], QUOTE)
                self.assertEqual(result["verification_status"], "partial")
                self.assertEqual(result["status"], "completed" if ident == "e2" else "partial")
                if ident == "none":
                    self.assertEqual(len(result["facts"]), 1)
                    self.assertEqual(result["unverified_findings"][0]["submitted_evidence_id"], "none")
                    self.assertIn("q2", result["unanswered"])
                else:
                    self.assertEqual(result["facts"][1]["citation_status"], "source_only")
                    self.assertEqual(result["unanswered"], {})

    def test_runtime_last_call_and_acceptance_repair(self):
        cfg = ExplorerConfig(max_tool_calls=1, max_iterations=4)
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version", "iterations": 3, "research_questions": ["Version?"]}, 4, 3)
        client = Mock()
        client.complete.side_effect = [call("web_call", {"request": "version"}),
            call("finish_exploration", {}),
            call("finish_exploration", REPORT)]
        progress = ProgressReporter(ctx, "batch")
        with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve", return_value=[SOURCE]) as lookup:
            result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task, Path(directory), client, progress, cfg)
            self.assertEqual(result["status"], "completed", result)
            self.assertEqual(result["budget"]["tool_calls_used"], 1)
            self.assertEqual(json.loads((Path(directory)/"evidence.json").read_text())["e1"], index_evidence("e1", SOURCE))
            self.assertEqual(result["facts"][0]["quote"], QUOTE)
            self.assertTrue((Path(directory)/"acceptance.json").exists())
            self.assertEqual(json.loads((Path(directory)/"tool_schemas.json").read_text()), client.complete.call_args_list[0].args[1])
            lookup.assert_called_once()
        for args in client.complete.call_args_list:
            self.assertEqual({t["function"]["name"] for t in args.args[1]},
                             {"web_call", "memory_call", "begin_report", "finish_exploration"})

    def test_eight_retrieval_calls_and_separate_report_reserve(self):
        cfg = ExplorerConfig()
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version", "iterations": 4, "research_questions": ["Version?"]}, 12, 4)
        client = Mock()
        client.complete.side_effect = [call("web_call", {"request": f"query {i}"}) for i in range(8)] + [
            call("web_call", {"request": "ninth"}),
            call("finish_exploration", {}),
            call("finish_exploration", REPORT)]
        progress = ProgressReporter(ctx, "batch")
        with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve", return_value=[SOURCE]) as lookup:
            result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task, Path(directory), client, progress, cfg)
            self.assertEqual(result["status"], "completed", result)
            self.assertEqual(lookup.call_count, 8)
            self.assertEqual(result["budget"]["tool_calls_used"], 8)
            self.assertEqual(result["budget"]["report_attempts_used"], 3)
            self.assertEqual(result["budget"]["retrieval_rounds_used"], 8)
            self.assertIn("stage_gate", result["report_history"][0]["reason"])
            self.assertEqual([r["accepted"] for r in result["report_history"]], [False, False, True])
            self.assertEqual(progress.snapshot("agent1")["budget"], result["budget"])
            self.assertEqual([c.kwargs["max_tokens"] for c in client.complete.call_args_list],
                             [1024]*8 + [4096]*3)
            self.assertTrue(all(c.args[1] is client.complete.call_args_list[0].args[1]
                                for c in client.complete.call_args_list))

    def test_explicit_reporting_transition_does_not_spend_tool_or_report_quota(self):
        cfg = ExplorerConfig()
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version", "iterations": 4, "research_questions": ["Version?"]}, 12, 4)
        client = Mock()
        transcript = []
        responses = iter([call("web_call", {"request": "version"}),
                          call("begin_report", {"unexpected": True}),
                          call("begin_report", {}),
                          call("begin_report", {}),
                          call("finish_exploration", REPORT)])
        def complete(messages, tools, cancel, **kwargs):
            transcript.append(json.loads(json.dumps(messages)))
            return next(responses)
        client.complete.side_effect = complete
        with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve", return_value=[SOURCE]) as lookup:
            result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task, Path(directory), client,
                                  ProgressReporter(ctx, "batch"), cfg)
            self.assertEqual(result["status"], "completed", result)
            lookup.assert_called_once()
            self.assertEqual(result["budget"]["tool_calls_used"], 1)
            self.assertEqual(result["budget"]["retrieval_rounds_used"], 3)
            self.assertEqual(result["budget"]["report_attempts_used"], 2)
            self.assertEqual(result["budget"]["close_reason"], "model requested reporting")
            self.assertIn("stage_gate", result["report_history"][0]["reason"])
            self.assertEqual([c.kwargs["max_tokens"] for c in client.complete.call_args_list],
                             [1024, 1024, 1024, 4096, 4096])
            self.assertEqual(transcript[3][-2]["role"], "tool")
            self.assertEqual(transcript[3][-1]["role"], "user")
            transition = json.loads(transcript[3][-2]["content"])
            self.assertEqual(transition["budget"]["report_attempts_used"], 0)
            self.assertEqual(transition["budget"]["tool_calls_used"], 1)
            self.assertTrue(transition["reporting"])
            self.assertTrue(all(c.args[1] is client.complete.call_args_list[0].args[1]
                                for c in client.complete.call_args_list))

    def test_first_truncation_with_evidence_enters_report_immediately(self):
        cfg = ExplorerConfig()
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version", "iterations": 4, "research_questions": ["Version?"]}, 12, 4)
        client = Mock()
        client.complete.side_effect = [call("web_call", {"request": "version"}),
                                       ExplorerGenerationLimit("truncated"), call("finish_exploration", REPORT)]
        with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve", return_value=[SOURCE]) as lookup:
            result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task, Path(directory), client,
                                  ProgressReporter(ctx, "batch"), cfg)
            self.assertEqual(result["status"], "completed", result)
            lookup.assert_called_once()
            self.assertEqual(result["budget"]["close_reason"], "generation limit with evidence")
            self.assertEqual(result["retrieval_generation_limits"], 1)
            self.assertEqual(result["budget"]["report_attempts_used"], 1)
            self.assertEqual([c.kwargs["max_tokens"] for c in client.complete.call_args_list], [1024, 1024, 4096])

    def test_no_evidence_truncation_allows_one_repair_then_reports(self):
        cfg = ExplorerConfig()
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version", "iterations": 4, "research_questions": ["Version?"]}, 12, 4)
        client = Mock()
        partial = {"status": "blocked", "summary": "No evidence.", "facts": [],
                   "unanswered": {"q1": "No successfully executed retrieval"}}
        client.complete.side_effect = [ExplorerGenerationLimit("truncated"), ExplorerGenerationLimit("truncated"),
                                       call("finish_exploration", partial)]
        with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve") as lookup:
            result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task, Path(directory), client,
                                  ProgressReporter(ctx, "batch"), cfg)
            lookup.assert_not_called()
            self.assertEqual(result["status"], "blocked")
            self.assertEqual(result["budget"]["close_reason"], "repeated generation limits without evidence")
            self.assertEqual(result["budget"]["tool_calls_used"], 0)
            self.assertEqual(result["budget"]["report_attempts_used"], 1)
            self.assertEqual([c.kwargs["max_tokens"] for c in client.complete.call_args_list], [1024, 1024, 4096])

    def test_report_truncation_and_bounded_failure(self):
        cfg = ExplorerConfig(max_tool_calls=1)
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version", "iterations": 2, "research_questions": ["Version?"]}, 12, 4)
        for last, status in ((call("finish_exploration", REPORT), "completed"),
                             (call("memory_call", {"request": "blocked"}), "partial")):
            client = Mock()
            client.complete.side_effect = [call("web_call", {"request": "version"}),
                                           ExplorerGenerationLimit("truncated"), {"content": "plain text"}, last]
            with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve", return_value=[SOURCE]) as lookup:
                result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task,
                                      Path(directory), client, ProgressReporter(ctx, "batch"), cfg)
                self.assertEqual(result["status"], status, result)
                self.assertEqual(result["budget"]["report_attempts_used"], 3)
                self.assertEqual(client.complete.call_count, 4)
                lookup.assert_called_once()
                if status == "partial":
                    self.assertEqual(result["verification_status"], "not_verified")
                    self.assertEqual(result["result"], "")

    def test_convergence_closes_retrieval_but_preserves_report(self):
        cfg = ExplorerConfig()
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=True, memory_access=False)
        task = assignment({"task": "Find version", "iterations": 4, "research_questions": ["Version?"]}, 12, 4)
        client = Mock()
        partial = {"status": "partial", "summary": "No sources retrieved.", "facts": [],
                   "unanswered": {"q1": "Lookup failed"}}
        client.complete.side_effect = [call("web_call", {"request": str(i)}) for i in range(3)] + [
            call("finish_exploration", partial)]
        with tempfile.TemporaryDirectory() as directory, patch("swarm.explorer_runtime.retrieve", side_effect=ValueError("failure")) as lookup:
            result = run_explorer(Mock(), ctx, ctx.cancel_event, "agent1", task,
                                  Path(directory), client, ProgressReporter(ctx, "batch"), cfg)
            self.assertEqual(result["budget"]["tool_calls_used"], 3)
            self.assertEqual(result["budget"]["report_attempts_used"], 1)
            self.assertEqual(result["budget"]["close_reason"], "consecutive unsuccessful actions")
            self.assertEqual(result["result"], partial["summary"])
            self.assertEqual(lookup.call_count, 3)

    def test_permission_denial_before_retrieval(self):
        ctx = SimpleNamespace(cancel_event=threading.Event(), web_access=False, memory_access=False)
        with self.assertRaisesRegex(ValueError, "access unavailable"):
            retrieve(Mock(), ctx, ctx.cancel_event, "web_call", "query")
        with self.assertRaisesRegex(ValueError, "access unavailable"):
            retrieve(Mock(), ctx, ctx.cancel_event, "memory_call", "query")

    def test_cpu_slot_probe_rejects_wrong_capacity(self):
        service = ExplorerService()
        cfg = ExplorerConfig()
        rows = [{"id": i, "n_ctx": 65536, "is_processing": False} for i in range(2)]
        service._get = Mock(side_effect=[rows, {"data": [{"id": cfg.model_alias}]}])
        self.assertEqual(service._probe(cfg), rows)
        service._get = Mock(return_value=[dict(r, n_ctx=32768) for r in rows])
        with self.assertRaisesRegex(RuntimeError, "65536"):
            service._probe(cfg)

    def test_two_concurrent_explorers_no_gpu_lease_or_snapshots(self):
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
        pool._ensure_gpu_workers = Mock()
        pool._capture_candidate = Mock()
        pool.progress = ProgressReporter(pool.ctx, "batch")
        pool.explorer_pool = ThreadPoolExecutor(2)
        self.addCleanup(pool.explorer_pool.shutdown)
        gate = threading.Event()
        self.addCleanup(gate.set)
        entered = threading.Barrier(3)
        def complete(messages, tools, cancel, **kwargs):
            if not any(m["role"] == "tool" for m in messages):
                entered.wait(timeout=5)
                gate.wait(5)
                return call("web_call", {"request": "version"})
            return call("finish_exploration", REPORT)
        pool.slots = {f"explorer{i+1}": {"worker_type": "explorer", "task_id": None,
            "client": SimpleNamespace(spec=SimpleNamespace(slot=i, context_size=65536), complete=complete)}
            for i in range(2)}
        job = {"task": "Find version", "iterations": 2, "research_questions": ["Version?"]}
        with patch("swarm.explorer_runtime.retrieve", return_value=[SOURCE]):
            with self.assertRaisesRegex(ValueError, "explorer1 requires worker_type=explorer; requested standard"):
                pool._dispatch_many({"assignments": [dict(job, worker_id="explorer1")]})
            pool._ensure_gpu_workers.assert_not_called()
            outcome = pool._dispatch_many({"worker_type": "explorer", "assignments": [dict(job, worker_id="explorer1"), job]})
            self.assertEqual(len(outcome["accepted"]), 2)
            self.assertEqual([r["worker_id"] for r in outcome["accepted"]], ["explorer1", "explorer2"])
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
            result = pool._collect_many({"task_ids": ["agent1","agent2"], "action": "reference", "reason": "Research"})
            self.assertEqual(len(result["results"]), 2)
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
            "client": SimpleNamespace(spec=SimpleNamespace(slot=0, context_size=65536))}}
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
        service._probe = Mock(return_value=[{"id": i, "is_processing": False} for i in range(2)])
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
            result = service.complete(cfg, 1, messages, tools, threading.Event())
            self.assertEqual(result["content"], "ok")
            self.assertEqual(session.post.call_args.kwargs["json"]["id_slot"], 1)
            self.assertEqual(session.post.call_args_list[0].kwargs["json"]["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(session.post.call_args.kwargs["json"]["chat_template_kwargs"], {"enable_thinking": False})
            session.post.side_effect = [rendered, tokenized, completion]
            service.complete(ExplorerConfig(enable_thinking=True), 1, messages, tools, threading.Event())
            self.assertEqual(session.post.call_args_list[-3].kwargs["json"]["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(session.post.call_args.kwargs["json"]["chat_template_kwargs"], {"enable_thinking": True})
            tokenized.json.return_value = {"tokens": [0]*40000}
            session.post.side_effect = [rendered, tokenized, completion]
            self.assertEqual(service.complete(cfg, 1, messages, tools, threading.Event())["content"], "ok")
            tokenized.json.return_value = {"tokens": [0]*(65536 - cfg.max_report_tokens - 32)}
            session.post.side_effect = [rendered, tokenized, completion]
            self.assertEqual(service.complete(cfg, 1, messages, tools, threading.Event())["content"], "ok")
            tokenized.json.return_value = {"tokens": [0]*(65536 - cfg.max_report_tokens - 31)}
            session.post.side_effect = [rendered, tokenized]
            with self.assertRaisesRegex(ValueError, "exceeds 64K"):
                service.complete(cfg, 1, messages, tools, threading.Event())

    def test_memory_does_not_trigger_gpu_drain(self):
        source = (Path(__file__).resolve().parents[1] / "assistant/src/assistant.py").read_text()
        fragment = source.split("            #Handle very large chunks of web results", 1)[0]
        self.assertNotIn("drain_evidence = None", fragment)
        self.assertIn("return pack_web_batch(results, background_models", source)
        self.assertNotIn("Observer compresses the evidence", source)


if __name__ == "__main__":
    unittest.main()
