"""No-model regression tests for raw rollover, restoration and recall caps."""
import ast
import json
import sys
import unittest
import uuid
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assistant/src"))
from memory.working_memory import split_working_turns, render_working_window, MAX_LIVE_TOKENS
from memory.layered_retrieval import MemoryRetrievalController, RetrievalRoute
from tools.estimate_tokens import estimate_tokens
from tools.current_chat_search import CurrentChatIndex, search_current_chat, get_chat_turn
from tools.retrieval_limits import MAX_RECALL_TOKENS
from tools.tool_registry import TOOLS


def turn(n, text):
    return {"index": n, "turn": [{"role": "user", "content": text}]}


class RawWorkingMemoryTests(unittest.TestCase):
    def test_suffix_and_archive_are_lossless(self):
        turns = [turn(i, f"evidence{i} " + "detail " * 1000) for i in range(1, 13)]
        original = deepcopy(turns)
        archived, recent = split_working_turns(turns)
        self.assertTrue(archived)
        self.assertEqual(archived + recent, original)
        self.assertEqual(recent[-1]["index"], 12)
        self.assertLessEqual(estimate_tokens(render_working_window(recent, len(archived))), MAX_LIVE_TOKENS)
        index = CurrentChatIndex()
        index.replace(archived + recent)
        self.assertTrue(index.search("evidence1", max_context_tokens=4000)["found"])
        self.assertEqual(index.get_turn(1, max_tokens=4000)["turn"], original[0]["turn"])
        self.assertEqual(turns, original)

    def test_oversized_latest_turn_stays_canonical(self):
        turns = [turn(1, "old"), turn(2, "BEGIN " + "word!? " * 25000 + " END")]
        archived, recent = split_working_turns(turns)
        self.assertEqual(archived + recent, turns)
        self.assertEqual(recent, [turns[-1]])
        rendered = render_working_window(recent, 1)
        self.assertLessEqual(estimate_tokens(rendered), MAX_LIVE_TOKENS)
        self.assertIn("BEGIN", rendered)
        self.assertIn(" END", rendered)
        self.assertIn("raw context omitted", rendered)
        index = CurrentChatIndex()
        index.replace(turns)
        result = index.get_turn(2, max_tokens=500)
        self.assertTrue(result["truncated"])
        self.assertLessEqual(result["token_count"], 500)

    def test_legacy_restore_repartitions_original_not_summary(self):
        # Run the actual Main methods without initializing GPU/model/DB globals.
        tree = ast.parse((ROOT / "assistant/src/main.py").read_text())
        main = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "Main")
        names = {"form_short_term_memory", "trim_working_memory", "_refresh_current_chat_index",
                 "reset_chat_state", "seed_from_chat_document"}
        main.body = [x for x in main.body if isinstance(x, ast.FunctionDef) and x.name in names]
        extracted = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "extract_turns")
        index = CurrentChatIndex()
        env = dict(json=json, uuid=uuid, split_working_turns=split_working_turns,
                   render_working_window=render_working_window, set_current_chat=index.replace,
                   clear_current_chat=index.clear)
        exec(compile(ast.Module(body=[extracted, main], type_ignores=[]), "<main methods>", "exec"), env)
        app = env["Main"]()
        app.short_term_memory, app.saved_turns, app.pending_profile_inputs = [], {}, []
        app.chat_state_generation = 0
        app.llm = Mock()
        turns = [turn(i, "detail " * 1800 + f"unique{i}") for i in range(1, 13)]
        self.assertTrue(app.seed_from_chat_document(json.dumps(turns), "STALE SUMMARY", 11))
        self.assertEqual(list(app.saved_turns.values()) + app.short_term_memory, turns)
        self.assertNotIn("STALE SUMMARY", app.form_short_term_memory())
        self.assertTrue(index.search("unique1", max_context_tokens=8000)["found"])
        self.assertEqual(app.llm.mock_calls, [])
        self.assertNotIn("stop_memory_compaction", (ROOT / "assistant/src/main.py").read_text())

    def test_explicit_recall_honors_larger_budget_and_rejects_invalid(self):
        controller = MemoryRetrievalController(Mock(), Mock())
        records = [{"text": "source " * 12000, "chat_id": "x", "turn_id": "t"}]
        controller.retrieve = Mock(return_value=(RetrievalRoute("deep_recall", True, True), [], records, "cpu_reranked"))
        small = controller.explicit("source", max_memory_tokens=1000)
        large = controller.explicit("source", max_memory_tokens=24000)
        self.assertLessEqual(small["estimated_tokens"], 1000)
        self.assertLessEqual(large["estimated_tokens"], 24000)
        self.assertGreater(large["estimated_tokens"], 10000)
        self.assertGreater(len(large["memories"][0]["text"]), len(small["memories"][0]["text"]))
        self.assertTrue(large["truncated"])
        controller.retrieve.reset_mock()
        for invalid in (0, 499, 24001, 500.0, True, "1000"):
            self.assertIn("error", controller.explicit("source", max_memory_tokens=invalid))
            self.assertIn("error", json.loads(search_current_chat("source", tokens=invalid)))
            self.assertIn("error", json.loads(get_chat_turn(1, max_tokens=invalid)))
        controller.retrieve.assert_not_called()

    def test_static_schemas_require_matching_budget(self):
        schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS}
        for name, arg in (("memory_call", "max_memory_tokens"), ("search_current_chat", "tokens"),
                          ("get_chat_turn", "max_tokens")):
            self.assertIn(arg, schemas[name]["required"])
            self.assertEqual(schemas[name]["properties"][arg]["minimum"], 500)
            self.assertEqual(schemas[name]["properties"][arg]["maximum"], MAX_RECALL_TOKENS)


if __name__ == "__main__":
    unittest.main()
