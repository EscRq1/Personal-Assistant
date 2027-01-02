"""Offline regression coverage for integrated semantic acceptance."""
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS
from resources.semantic_review import prepare, parse_report, review_completion

REVIEW = {"criteria": [{"id": "c1", "text": "test passes"}],
          "evidence": [{"id": "r1", "excerpt": "PASS"}]}


def task(dag=False):
    c = AgentControl("Build project", defer_final_acceptance=True)
    args = {"objective": "Build project", "success_criteria": ["test passes"]}
    stages = [{"id": "implementation", "title": "Implement", "phase": "implement", "priority": 0},
              {"id": "delivery", "title": "Deliver", "phase": "finalize", "priority": 3}]
    if dag:
        args["dag"] = {"stages": stages, "nodes": [
            {"id": ident, "stage": stage, "task": ident, "flags": [flag], "complexity": "low",
             "importance": "high", "predecessors": deps}
            for ident, stage, flag, deps in [
                ("impl", "implementation", "backend_implementation", []),
                ("deliver", "delivery", "delivery", ["impl"])] ]}
    else:
        args["steps"] = stages
    c.control("begin_task", args)
    messages = []
    for i, stage in enumerate(stages, 1):
        c.enforce_stage_limit()
        ident = f"r{i}"
        args = {"stage_id": stage["id"], "summary": "work", "command": "echo PASS"}
        c.charge_stage_calls([{"id": ident, "function": {"name": "sandbox_exec", "arguments": json.dumps(args)}}], {"sandbox_exec"})
        c.observe("sandbox_exec", ident, args, {"exit_code": 0})
        messages.append({"role": "tool", "tool_call_id": ident, "content": "PASS"})
        done = {"stage_id": stage["id"], "summary": "done", "evidence_ids": [ident]}
        if dag:
            done["node_id"] = c.active_dag_node().id
        c.control("marked_current_stage_done", done)
    return c, messages


class SemanticTests(unittest.TestCase):
    def test_verdict_and_citation_validation(self):
        def result(verdict, ids):
            return json.dumps({"criteria": [{"id": "c1", "verdict": verdict,
                                              "evidence_ids": ids, "reason": "test"}]})
        self.assertEqual(parse_report(result("supported", ["r1"]), REVIEW)["status"], "supported")
        self.assertEqual(parse_report(result("contradicted", ["r1"]), REVIEW)["status"], "contradicted")
        self.assertEqual(parse_report(result("supported", []), REVIEW)["status"], "insufficient")
        with self.assertRaises(ValueError):
            parse_report(result("supported", ["fabricated"]), REVIEW)
        self.assertEqual(parse_report('{"criteria":[]}', REVIEW)["status"], "insufficient")

    def test_final_evidence_sequential_and_dag(self):
        for dag in (False, True):
            with self.subTest(dag=dag):
                c, messages = task(dag)
                self.assertEqual(c.task_status, "checking")
                messages.append({"role": "tool", "tool_call_id": "unrelated", "content": "bad"})
                review = prepare(c, messages)
                self.assertEqual({e["id"] for e in review["evidence"]}, {"r1", "r2"})
                c.outcomes["r1"]["failed"] = True
                self.assertEqual([e["id"] for e in prepare(c, messages)["evidence"]], ["r2"])
                self.assertIsNone(prepare(c, []))
                check = {"status": "passed", "stdout": "test ok"}
                self.assertEqual(prepare(c, [], [check])["evidence"][0]["id"], "check:1")

    def test_cold_start_and_old_env_no_longer_controls_review(self):
        config = SimpleNamespace(enabled=True, slots=1, model_alias="LFM3")
        service = SimpleNamespace(config=None, slots=[threading.Lock()])
        def start(config, cancel):
            service.config = config
        service.ensure = Mock(side_effect=start)
        with patch.dict(os.environ, {"ASSISTANT_EXPERIMENTAL_SEMANTIC_REVIEW": "0"}), \
                patch("resources.semantic_review._review_request", return_value={"status": "supported"}) as request:
            cancel = threading.Event()
            result = review_completion(REVIEW, cancel, service=service, config=config)
            self.assertEqual(result["status"], "supported")
            service.ensure.assert_called_once_with(config, cancel)
            request.assert_called_once()
            self.assertFalse(service.slots[0].locked())

    def test_disabled_busy_timeout_or_start_failure(self):
        config = SimpleNamespace(enabled=True, slots=1, model_alias="LFM3")
        lock = threading.Lock()
        service = SimpleNamespace(config=config, slots=[lock], ensure=Mock())
        cancel = threading.Event()
        with patch("resources.semantic_review._review_request") as request:
            with lock:
                self.assertEqual(review_completion(REVIEW, cancel, service=service)["reason"], "No idle explorer slot")
                request.assert_not_called()
            request.side_effect = TimeoutError()
            self.assertEqual(review_completion(REVIEW, cancel, service=service)["status"], "unavailable")
            self.assertFalse(lock.locked())
            service.ensure.side_effect = RuntimeError("cannot load")
            self.assertEqual(review_completion(REVIEW, cancel, service=service)["status"], "unavailable")
            service.ensure.reset_mock()
            config.enabled = False
            self.assertEqual(review_completion(REVIEW, cancel, service=service)["status"], "unavailable")
            service.ensure.assert_not_called()
            self.assertEqual(review_completion(None, cancel, service=service)["status"], "insufficient")
            service.ensure.assert_not_called()

    def test_status_matrix_and_checkpoint(self):
        for checks, verdict, expected in [
            ([], "supported", "completed"), ([], "contradicted", "partial"),
            ([], "insufficient", "completed"), ([], "unavailable", "completed"),
            ([{"status": "passed"}], "contradicted", "completed"),
            ([{"status": "failed"}], "supported", "partial"),
        ]:
            with self.subTest(checks=checks, verdict=verdict):
                c, _ = task()
                before = json.dumps(c.prompt_tools(TASK_TOOLS))
                c.apply_verification(checks, {"status": verdict})
                self.assertEqual(c.task_status, expected)
                self.assertIn("semantic_review_" + verdict, c.active_flags)
                self.assertEqual(c.snapshot()["completion"]["semantic_review"]["status"], verdict)
                self.assertEqual(before, json.dumps(c.prompt_tools(TASK_TOOLS)))
                if checks and verdict == "contradicted":
                    self.assertIn("semantic_review_conflict", c.active_flags)

    def test_partial_stage_never_promoted(self):
        c, _ = task()
        c.stages[0]["status"] = "forced_partial"
        c.apply_verification([{"status": "passed"}], {"status": "supported"})
        self.assertEqual(c.task_status, "partial")


if __name__ == "__main__":
    unittest.main()
