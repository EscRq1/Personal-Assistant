"""Regression tests against a memory collection double; no models or Chroma required."""
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from memory.chat_finalization import finalize_saved_chat, process_pending_chats, persist_session
from common.user_approvals import filter_desktop_tools, has_tool_access, ask_tool_access


class History:
    def __init__(self):
        self.rows = {}

    def get(self, ids=None, include=None, where=None):
        keys = ids if ids is not None else list(self.rows)
        keys = [key for key in keys if key in self.rows and
                (where is None or self.rows[key][1]["notSaved"] == where["notSaved"])]
        return {"ids": keys, "documents": [self.rows[key][0] for key in keys],
                "metadatas": [dict(self.rows[key][1]) for key in keys]}

    def update(self, ids, metadatas):
        self.rows[ids[0]] = self.rows[ids[0]][0], dict(metadatas[0])

    def add_history(self, document, metadata):
        key = str(len(self.rows) + 1)
        self.rows[key] = document, dict(metadata)
        return key

    def update_history(self, chat_id, text, metadata):
        self.rows[chat_id] = text, dict(metadata)
        return True


class Tests(unittest.TestCase):
    def setUp(self):
        self.history = History()
        self.resources = Mock()
        self.assistant = SimpleNamespace(
            finalize_lock=threading.RLock(), memory=SimpleNamespace(
                history=self.history, update_turn_metadata=Mock()),
            make_chat_summary=Mock(return_value={"title": "Final label", "snippet": "Summary"}),
            auto_update_profile=Mock(), finalize_knowledge=Mock(), llm=SimpleNamespace(resources=self.resources))
        self.extract = lambda turns: turns
        self.transcript = lambda turns: str(turns)

    def add_chat(self, key, date, pending=1, **extra):
        self.history.rows[key] = ("[]", dict(title="New Chat " + key, snippet="Pending",
            notSaved=pending, updated_at=date, pending_profile_inputs=json.dumps(["User input " + key]), **extra))

    def test_batch_recovery_and_order(self):
        self.add_chat("2", "2026-12-21")
        self.add_chat("1", "2026-12-20", manual_title=True)
        self.add_chat("0", "2026-12-19", pending=0)
        self.assertEqual(process_pending_chats(self.assistant, self.extract, self.transcript,
            release_observer=True), [])
        self.assertEqual(self.assistant.auto_update_profile.call_args_list[0].args, ("User input 1",))
        self.assertEqual(self.history.rows["1"][1]["title"], "New Chat 1")
        self.assertEqual(self.history.rows["2"][1]["title"], "Final label")
        self.assertEqual(self.history.rows["2"][1]["notSaved"], 0)
        self.assertEqual(self.history.rows["2"][0], "[]")
        self.assertEqual(self.history.rows["2"][1]["pending_profile_inputs"], "[]")
        self.assertEqual(self.assistant.make_chat_summary.call_count, 2)
        self.resources.acquire.assert_called_once_with("none")
        process_pending_chats(self.assistant, self.extract, self.transcript)
        self.assertEqual(self.assistant.make_chat_summary.call_count, 2)

    def test_failure_keeps_pending_and_retries(self):
        self.add_chat("1", "2026-12-20")
        self.assistant.auto_update_profile.side_effect = RuntimeError("observer failed")
        with self.assertLogs(level="ERROR"):
            failed = process_pending_chats(self.assistant, self.extract, self.transcript)
        self.assertEqual(failed, ["1"])
        self.assertEqual(self.history.rows["1"][1]["notSaved"], 1)
        self.assertEqual(json.loads(self.history.rows["1"][1]["pending_profile_inputs"]), ["User input 1"])
        self.assistant.auto_update_profile.side_effect = None
        finalize_saved_chat(self.assistant, "1", self.extract, self.transcript)
        self.assertEqual(self.history.rows["1"][1]["notSaved"], 0)

    def test_graph_failure_does_not_repeat_completed_metadata_phases(self):
        self.add_chat("1", "2026-12-20")
        self.assistant.finalize_knowledge.side_effect = RuntimeError("graph failed")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(process_pending_chats(self.assistant, self.extract, self.transcript), ["1"])
        self.assertEqual(self.history.rows["1"][1]["notSaved"], 1)
        self.assertEqual(json.loads(self.history.rows["1"][1]["pending_profile_inputs"]), [])
        self.assistant.finalize_knowledge.side_effect = None
        finalize_saved_chat(self.assistant, "1", self.extract, self.transcript)
        self.assertEqual(self.history.rows["1"][1]["notSaved"], 0)
        self.assistant.make_chat_summary.assert_called_once()
        self.assistant.auto_update_profile.assert_called_once()
        self.assertEqual(self.assistant.finalize_knowledge.call_count, 2)

    def test_checkpoint_is_durable_and_preserves_pending_inputs(self):
        assistant = self.assistant
        assistant.memory.add_history = self.history.add_history
        assistant.memory.update_history = self.history.update_history
        assistant.current_chat_id = None
        assistant.sandbox_context_id = "draft"
        assistant.compacted_short_term_memory = ""
        assistant.last_compacted_turn = 0
        assistant.pending_profile_inputs = ["first"]
        turns = [{"index": 1, "turn": [{"role": "user", "content": "first"}]}]
        bind = Mock()
        def save():
            return persist_session(assistant, None, lambda: turns, json.dumps, int, bind)
        payload, code = save()
        self.assertEqual(code, 200)
        key = payload["chat_id"]
        self.assertEqual(self.history.rows[key][1]["title"], "New Chat 1")
        self.assertEqual(self.history.rows[key][1]["notSaved"], 1)
        self.assertEqual(assistant.pending_profile_inputs, [])
        # Subsequent checkpoints update same chat and append only new user text.
        turns.append({"index": 2, "turn": [{"role": "user", "content": "second"}]})
        assistant.pending_profile_inputs = ["second"]
        self.assertEqual(save()[0]["chat_id"], key)
        self.assertEqual(save()[0]["chat_id"], key)
        self.assertEqual(len(self.history.rows), 1)
        self.assertEqual(json.loads(self.history.rows[key][1]["pending_profile_inputs"]), ["first", "second"])
        self.assertEqual(json.loads(self.history.rows[key][0]), turns)
        # Simulated restart processes only persisted input; no live state needed.
        process_pending_chats(self.assistant, self.extract, self.transcript)
        self.assertEqual(self.history.rows[key][1]["notSaved"], 0)
        self.assertEqual(save()[0]["chat_id"], key)
        self.assertEqual(self.history.rows[key][1]["notSaved"], 0)

    def test_rag_switch_independent_of_explicit_tool(self):
        from memory.preparation import recall_skip_reason
        for auto in (False, True):
            for explicit in (False, True):
                ctx = SimpleNamespace(extended_rag=auto, memory_access=explicit, cancel_event=threading.Event())
                tools = [{"function": {"name": name}} for name in ("memory_call", "ask_memory_access", "write_notebook")]
                self.assertEqual(recall_skip_reason(ctx), None if auto else "extended_rag_disabled")
                self.assertEqual(has_tool_access(ctx, "memory"), explicit)
                self.assertEqual([t["function"]["name"] for t in filter_desktop_tools(tools, ctx)],
                                 ["memory_call" if explicit else "ask_memory_access", "write_notebook"])


if __name__ == "__main__":
    unittest.main()
