import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from memory.observer_graph import (TOOLS, extract_chunk, prepare_batch, reference_catalog,
                                   source_passages, MAX_REPAIR_REFERENCE_IDS)


def call(name, args):
    return {"content": "", "tool_calls": [{"id": "call_" + name, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}


def entity(ident, name):
    return {"id": ident, "name": name, "type": "software"}


class ObserverReferenceTests(unittest.TestCase):
    def setUp(self):
        self.block = [{"index": 1, "turn": [{"role": "user",
                          "content": "Example App version 2 uses Example DB."}]}]
        self.sources = source_passages(self.block)
        self.app = entity("app", "Example App")
        self.db = entity("db", "Example DB")
        self.prop = {"subject": "app", "predicate": "version", "kind": "property",
                     "value": 2, "source_id": "s1"}
        self.rel = {"subject": "app", "predicate": "uses", "kind": "relationship",
                    "target": "db", "source_id": "s1"}

    def test_repair_feedback_and_reference_scope(self):
        responses = iter([
            call("submit_knowledge", {"entities": [self.app, self.db], "assertions": [self.prop]}),
            call("submit_knowledge", {"entities": [], "assertions": [self.rel]}),
            call("submit_knowledge", {"entities": [self.db], "assertions": [dict(self.rel, predicate="")]}),
            call("submit_knowledge", {"entities": [self.db], "assertions": [self.rel]}),
            call("finish_finalization", {"no_knowledge": False}),
        ])
        snapshots = []
        static_tools = deepcopy(TOOLS)
        def complete(messages, tools):
            self.assertEqual(tools, static_tools)
            snapshots.append(deepcopy(messages))
            return next(responses)
        batches, partial = extract_chunk(Mock(), self.block, complete)
        self.assertFalse(partial)
        self.assertEqual(len(batches), 2)
        unknown = json.loads(snapshots[2][-1]["content"])
        self.assertIn("Unknown target reference 'db'", unknown["error"])
        self.assertEqual([e["id"] for e in unknown["reference_catalog"]["known_ids"]], ["app"])
        self.assertEqual(unknown["reference_catalog"]["source_ids"], ["s1"])
        field = json.loads(snapshots[3][-1]["content"])
        self.assertIn("assertion.predicate", field["error"])
        self.assertEqual(batches[1]["assertions"][0]["target"], "db")

    def test_partial_submission_keeps_only_valid_source_backed_claim(self):
        batch, rejected, _ = prepare_batch(
            {"entities": [self.app, self.db],
             "assertions": [self.prop, dict(self.rel, source_id="invented")]},
            self.block, self.sources, {})
        self.assertEqual([e["id"] for e in batch["entities"]], ["app"])
        self.assertEqual(batch["assertions"][0]["quote"], self.sources["s1"]["text"])
        self.assertEqual(rejected[0]["index"], 1)
        self.assertIn("Unknown source_id", rejected[0]["error"])

    def test_reference_catalog_bounded(self):
        known = {str(i): entity(str(i), "Name " + str(i)) for i in range(20)}
        sources = {"s" + str(i): {} for i in range(20)}
        result = reference_catalog(known, sources)
        self.assertEqual(len(result["known_ids"]), MAX_REPAIR_REFERENCE_IDS)
        self.assertEqual(len(result["source_ids"]), MAX_REPAIR_REFERENCE_IDS)
        self.assertEqual(result["known_ids_omitted"], 20 - MAX_REPAIR_REFERENCE_IDS)
        self.assertEqual(result["source_ids_omitted"], 20 - MAX_REPAIR_REFERENCE_IDS)


if __name__ == "__main__":
    unittest.main()
