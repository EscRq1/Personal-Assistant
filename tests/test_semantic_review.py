"""Offline test for the optional reviewer; never launches a CPU/GPU model."""
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from resources.semantic_review import ENABLE_ENV, prepare, parse_report, review_completion

REVIEW = {"criteria": [{"id":"c1", "text":"test passes"}], "evidence": [{"id":"r1", "excerpt":"PASS"}]}


class SemanticTests(unittest.TestCase):
    def test_off_is_noop(self):
        with patch.dict(os.environ, {ENABLE_ENV:"0"}):
            self.assertIsNone(prepare(None, {}, []))
            self.assertEqual(review_completion(REVIEW, threading.Event(), service=None)["status"], "skipped")

    def test_verdict_and_citation_validation(self):
        def result(verdict, ids):
            return json.dumps({"criteria":[{"id":"c1", "verdict":verdict, "evidence_ids":ids, "reason":"test"}]})
        self.assertEqual(parse_report(result("supported", ["r1"]), REVIEW)["status"], "supported")
        self.assertEqual(parse_report(result("contradicted", ["r1"]), REVIEW)["status"], "contradicted")
        self.assertEqual(parse_report(result("supported", []), REVIEW)["status"], "insufficient")
        with self.assertRaises(ValueError): parse_report(result("supported", ["fabricated"]), REVIEW)
        self.assertEqual(parse_report('{"criteria":[]}', REVIEW)["status"], "insufficient")

    def test_only_successful_evidence_and_eligible_reviews(self):
        c = SimpleNamespace(active_stage=lambda: {"id":"f","phase":"finalize"},
                            active_dag_node=lambda: None, criteria=["check output"],
                            outcomes={"r1":{"tool":"sandbox_exec"}}, _completion_receipts=lambda *a: (["r1","bad"], ["r1"]))
        with patch.dict(os.environ, {ENABLE_ENV:"1"}):
            args = {"summary":"finished","evidence_ids":["r1","bad"]}
            messages = [{"role":"tool","tool_call_id":"r1","content":"output"},
                        {"role":"tool","tool_call_id":"bad","content":"ignore"}]
            self.assertIsNone(prepare(c,args,messages,swarm_active=True))
            review = prepare(c,args,messages)
            self.assertEqual([e["id"] for e in review["evidence"]], ["r1"])
            self.assertIsNone(prepare(c,args,[]))

    def test_no_cold_start_no_slot_stealing_and_fail_open(self):
        config = SimpleNamespace(enabled=True, slots=1, model_alias="LFM3")
        lock = threading.Lock()
        service = SimpleNamespace(config=None, process=None, slots=[lock])
        cancel = threading.Event()
        with patch.dict(os.environ, {ENABLE_ENV:"1"}), patch("resources.semantic_review._warm_request") as request:
            self.assertEqual(review_completion(REVIEW,cancel,service=service)["status"], "unavailable")
            request.assert_not_called()
            service.config = config
            with lock:
                self.assertEqual(review_completion(REVIEW,cancel,service=service)["reason"], "No idle explorer slot")
                request.assert_not_called()
            request.side_effect = TimeoutError()
            result = review_completion(REVIEW,cancel,service=service)
            self.assertEqual(result["status"], "unavailable")
            self.assertTrue(result["advisory_only"])
            self.assertFalse(lock.locked())
            request.side_effect = None
            request.return_value = {"status":"contradicted","advisory_only":True}
            self.assertEqual(review_completion(REVIEW,cancel,service=service)["status"],"contradicted")
            self.assertFalse(lock.locked())


if __name__ == "__main__":
    unittest.main()
