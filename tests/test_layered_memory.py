import asyncio
import json
import sys
import tempfile
import threading
import sqlite3
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from memory.knowledge_graph import KnowledgeGraph, validate_batch
from memory.observer_graph import finalize_graph, TOOLS, chunks, source_passages, prepare_batch
from memory.layered_retrieval import MemoryRetrievalController, route_query
from memory.preparation import prepare_turn, recall_skip_reason
from memory.rag_gates import RAGGate
from resources.background_model_manager import BackgroundModelManager


def turn(index, user, assistant=""):
    return {"index": index, "turn": [{"role": "user", "content": user},
                                     {"role": "assistant", "content": assistant}]}


def property_batch(index, value, quote, *, replace=False, aliases=()):
    return {"entities": [{"id": "pc", "name": "Workstation", "type": "hardware", "aliases": list(aliases)}],
            "assertions": [{"subject": "pc", "predicate": "ram_gb", "kind": "property", "value": value,
                            "role": "user", "turn": index, "quote": quote, "replace": replace}]}


def message(name, args):
    return {"content": "", "tool_calls": [{"id": "call_" + name, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)}}]}


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.graph = KnowledgeGraph(Path(self.tmp.name)/"graph.db")

    def test_graph_provenance_dedup_alias_temporal_and_delete(self):
        old = [turn(1, "My Workstation (Rig) has 64 GB RAM")]
        batch = property_batch(1, 64, "Workstation (Rig) has 64 GB RAM", aliases=["Rig"])
        self.graph.commit("old", old, [batch], "2026-01-01")
        self.graph.commit("old", old, [batch], "2026-01-01")  # retry idempotent
        self.assertEqual(len(self.graph.lookup("Rig")), 1)
        results = self.graph.search("Workstation")
        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0]["sources"]), 1)
        current = [turn(2, "I upgraded my Workstation to 128 GB RAM")]
        correction = property_batch(2, 128, "upgraded my Workstation to 128 GB RAM", replace=True)
        self.graph.commit("new", current, [correction], "2026-02-01")
        self.assertEqual([r["object"] for r in self.graph.search("my RAM")], [128])
        old_current = self.graph.search("Workstation", history=True)
        self.assertEqual({r["object"]: r["status"] for r in old_current}, {128: "active", 64: "historical"})
        self.graph.delete_chat("new")
        self.assertEqual(self.graph.search("Workstation")[0]["object"], 64)
        self.graph.delete_chat("old")
        self.assertEqual(self.graph.lookup("Rig"), [])
        self.assertEqual(self.graph.search("Workstation"), [])

    def test_browse_directory_filters_aliases_properties_and_link_navigation(self):
        turns = [turn(1, "Workstation (Rig) has 64 GB RAM and runs Linux")]
        batch = property_batch(1, 64, "Workstation (Rig) has 64 GB RAM", aliases=["Rig"])
        batch["entities"].append({"id": "os", "name": "Linux", "type": "software", "aliases": []})
        batch["assertions"].append({"subject": "pc", "predicate": "runs", "kind": "relationship",
                                    "target": "os", "role": "user", "turn": 1, "quote": "runs Linux"})
        self.graph.commit("chat", turns, [batch], "2026")
        page = self.graph.browse_entities(limit=1)
        self.assertEqual(page["total"], 2)
        self.assertTrue(page["has_more"])
        self.assertNotEqual(page["entities"][0]["id"], self.graph.browse_entities(offset=1, limit=1)["entities"][0]["id"])
        self.assertEqual(self.graph.browse_entities(entity_type="hardware")["total"], 1)
        for q in ("rig", "workstation", "ram gb", "64"):
            self.assertEqual(self.graph.browse_entities(q)["entities"][0]["name"], "Workstation")
        pc = self.graph.browse_entities("rig")["entities"][0]["id"]
        details = self.graph.entity_details(pc)
        self.assertIn("Rig", details["entity"]["aliases"])
        related = next(a for a in details["assertions"] if a["kind"] == "relationship")
        self.assertEqual(self.graph.entity_details(related["target_id"])["entity"]["name"], "Linux")
        self.assertEqual(related["subject_id"], pc)
        self.assertEqual(related["sources"][0]["quote"], "runs Linux")
        self.assertIsNone(self.graph.entity_details("0"*32))
        with self.assertRaises(ValueError):
            self.graph.entity_details("invalid")
        for kwargs in ({"limit": 61}, {"offset": -1}, {"entity_type": "unknown"}):
            with self.assertRaises(ValueError):
                self.graph.browse_entities(**kwargs)

    def test_invalid_source_and_unknown_entity_rollback(self):
        turns = [turn(1, "Workstation has 64 GB RAM")]
        good = property_batch(1, 64, "Workstation has 64 GB RAM")
        bad = property_batch(1, 128, "invented quote")
        with self.assertRaises(ValueError):
            self.graph.commit("c", turns, [good, bad], "2026")
        self.assertFalse(self.graph.lookup("Workstation"))
        bad = property_batch(1, 64, "Workstation has 64 GB RAM")
        bad["assertions"][0]["subject"] = "missing"
        with self.assertRaises(ValueError):
            validate_batch(bad, turns)
        bad = property_batch(1, 64, "Workstation has 64 GB RAM", aliases=["fabricated"])
        with self.assertRaises(ValueError):
            validate_batch(bad, turns)

    def test_observer_tools_finalization_incremental_and_edited_chat(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        b = property_batch(1, 64, "Workstation has 64 GB RAM")
        model = Mock(side_effect=[message("lookup_entities", {"query": "Workstation"}),
                                  message("submit_knowledge", b),
                                  message("finish_finalization", {"no_knowledge": False})])
        finalize_graph(self.graph, "chat", turns, "2026-01", model)
        self.assertEqual(model.call_count, 3)
        self.assertEqual(model.call_args_list[0].args[1], TOOLS)
        finalize_graph(self.graph, "chat", turns, "2026-01", model)
        self.assertEqual(model.call_count, 3)
        turns.append(turn(2, "I upgraded Workstation to 128 GB RAM"))
        b2 = property_batch(2, 128, "upgraded Workstation to 128 GB RAM", replace=True)
        model.side_effect = [message("submit_knowledge", b2), message("finish_finalization", {"no_knowledge": False})]
        finalize_graph(self.graph, "chat", turns, "2026-02", model)
        self.assertNotIn("64 GB RAM", model.call_args_list[3].args[0][1]["content"])
        self.assertEqual(self.graph.search("Workstation")[0]["object"], 128)
        turns = [turn(1, "My Workstation has 32 GB RAM")]
        b3 = property_batch(1, 32, "Workstation has 32 GB RAM")
        model.side_effect = [message("submit_knowledge", b3), message("finish_finalization", {"no_knowledge": False})]
        finalize_graph(self.graph, "chat", turns, "2026-03", model)
        self.assertEqual([r["object"] for r in self.graph.search("Workstation", history=True)], [32])

    def test_source_ids_resolve_exact_quotes_and_reject_fabricated_ids(self):
        turns = [turn(4, "My Workstation has 64 GB RAM", "It has 128 GB RAM")]
        batch = property_batch(4, 64, "unused", aliases=["fabricated"])
        a = batch["assertions"][0]
        for k in ("quote", "turn", "role"):
            a.pop(k)
        a["source_id"] = "s1"
        batch["assertions"] += [dict(a, source_id="s999", value=1024),
                                dict(a, source_id="s2", value=128, replace=True)]
        result, rejected, omitted = prepare_batch(batch, turns, source_passages(turns), {})
        self.assertEqual(len(result["assertions"]), 1)
        self.assertEqual(result["assertions"][0]["quote"], "My Workstation has 64 GB RAM")
        self.assertEqual(result["assertions"][0]["role"], "user")
        self.assertEqual(result["assertions"][0]["turn"], 4)
        self.assertEqual([r["index"] for r in rejected], [1, 2])
        self.assertEqual(omitted, 1)
        self.graph.commit("source_ids", turns, [result], "2026")
        self.assertEqual(self.graph.search("Workstation")[0]["object"], 64)

    def test_source_passages_never_span_truncated_middle(self):
        turns = [turn(7, "prefix " * 800 + "MIDDLE" + " suffix" * 800)]
        block = next(chunks(turns))
        passages = source_passages(block)
        self.assertGreater(len(passages), 2)
        for passage in passages.values():
            self.assertIn(passage["text"], turns[0]["turn"][0]["content"])
            self.assertLessEqual(len(passage["text"]), 450)
            self.assertNotIn("MIDDLE", passage["text"])
            self.assertNotIn("omitted", passage["text"])

    def test_partial_submission_and_multi_lookup_recover(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        archive = property_batch(1, 32, "Workstation has 32 GB RAM")
        self.graph.commit("old", [turn(1, "Workstation has 32 GB RAM")], [archive], "2025")
        canonical = self.graph.lookup("Workstation")[0]["id"]
        batch = {"entities": [], "assertions": [
            {"subject": canonical, "predicate": "ram_gb", "kind": "property", "value": 64, "source_id": "s1"},
            {"subject": canonical, "predicate": "unknown", "kind": "property", "value": 1, "source_id": "s99"}]}
        calls = [message("lookup_entities", {"query": "Workstation"})["tool_calls"][0] for _ in range(5)]
        model = Mock(side_effect=[{"content": "", "tool_calls": calls},
                                  message("submit_knowledge", batch),
                                  message("finish_finalization", {"no_knowledge": False})])
        finalize_graph(self.graph, "new", turns, "2026", model)
        result = json.loads(model.call_args_list[2].args[0][-2]["content"])
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["rejected"][0]["index"], 1)
        self.assertEqual({r["object"] for r in self.graph.search("Workstation")}, {32, 64})
        self.assertFalse(self.graph.pending("new", turns)[0])

    def test_wholly_invalid_attempt_cannot_be_silently_finalized_empty(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        b = property_batch(1, 64, "invented quote")
        model = Mock(side_effect=[message("submit_knowledge", b)] +
                     [message("finish_finalization", {"no_knowledge": True})] * 5)
        with self.assertRaises(RuntimeError):
            finalize_graph(self.graph, "chat", turns, "2026", model)
        self.assertEqual(self.graph.pending("chat", turns)[0], turns)

    def test_round_convergence_keeps_verified_claims_and_marks_partial(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        b = property_batch(1, 64, "Workstation has 64 GB RAM")
        model = Mock(side_effect=[message("submit_knowledge", b)] * 4)
        finalize_graph(self.graph, "chat", turns, "2026", model)
        self.assertEqual(model.call_count, 4)
        with self.graph.connect() as db:
            self.assertEqual(db.execute("SELECT status FROM finalized_chat").fetchone()[0], "partial")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM support").fetchone()[0], 1)
        self.assertFalse(self.graph.pending("chat", turns)[0])

    def test_reuse_local_id_or_exact_name_across_batches(self):
        turns = [turn(1, "My Workstation has 64 GB RAM and runs Linux")]
        b = property_batch(1, 64, "Workstation has 64 GB RAM")
        second = {"entities": [], "assertions": [
            {"subject": "pc", "predicate": "os", "kind": "property", "value": "Linux", "source_id": "s1"},
            {"subject": "Workstation", "predicate": "ram_gb", "kind": "property", "value": 64, "source_id": "s1"}]}
        model = Mock(side_effect=[message("submit_knowledge", b),
                                  message("submit_knowledge", second),
                                  message("finish_finalization", {"no_knowledge": False})])
        finalize_graph(self.graph, "chat", turns, "2026", model)
        self.assertEqual({r["object"] for r in self.graph.search("Workstation")}, {64, "Linux"})

    def test_retry_once_after_no_accepted_assertions(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        bad = property_batch(1, 64, "invented")
        good = property_batch(1, 64, "Workstation has 64 GB RAM")
        model = Mock(side_effect=[message("submit_knowledge", bad)] * 3 +
                     [message("submit_knowledge", good), message("finish_finalization", {"no_knowledge": False})])
        finalize_graph(self.graph, "chat", turns, "2026", model)
        self.assertEqual(model.call_count, 5)
        self.assertIn("Recovery attempt", model.call_args_list[3].args[0][0]["content"])
        self.assertEqual(self.graph.search("Workstation")[0]["object"], 64)

    def test_read_rounds_bounded_and_cached(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        b = property_batch(1, 64, "Workstation has 64 GB RAM")
        model = Mock(side_effect=[message("lookup_entities", {"query": "Workstation"})] * 4 +
                     [message("submit_knowledge", b), message("finish_finalization", {"no_knowledge": False})])
        from unittest.mock import patch
        with patch.object(self.graph, "lookup", wraps=self.graph.lookup) as lookup:
            finalize_graph(self.graph, "chat", turns, "2026", model)
            lookup.assert_called_once()
        results = [json.loads(m["content"]) for m in model.call_args_list[-1].args[0] if m["role"] == "tool"]
        self.assertTrue(any(isinstance(r, dict) and r.get("status") == "lookup_closed" for r in results))

    def test_oversized_parallel_batch_defers_overflow_with_valid_receipts(self):
        from copy import deepcopy
        from unittest.mock import patch
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        b = property_batch(1, 64, "Workstation has 64 GB RAM")
        calls = [message("lookup_entities", {"query": f"entity number {i}"})["tool_calls"][0]
                 for i in range(10)]
        responses = iter([{"content": "", "tool_calls": calls},
                          message("submit_knowledge", b),
                          message("finish_finalization", {"no_knowledge": False})])
        snapshots = []
        def complete(messages, tools):
            snapshots.append(deepcopy(messages))
            return next(responses)
        with patch.object(self.graph, "lookup", wraps=self.graph.lookup) as lookup:
            finalize_graph(self.graph, "chat", turns, "2026", complete)
            self.assertEqual(lookup.call_count, 8)
        transcript = snapshots[1]
        advertised = transcript[-11]["tool_calls"]
        receipts = transcript[-10:]
        self.assertEqual([c["id"] for c in advertised], [r["tool_call_id"] for r in receipts])
        self.assertEqual(len(set(r["tool_call_id"] for r in receipts)), 10)
        for receipt in receipts[-2:]:
            self.assertEqual(json.loads(receipt["content"])["status"], "deferred")
            self.assertFalse(json.loads(receipt["content"])["executed"])
        self.assertEqual(self.graph.search("Workstation")[0]["object"], 64)

    def test_extreme_parallel_batch_rejected_without_admitting_tool_message(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        b = property_batch(1, 64, "Workstation has 64 GB RAM")
        calls = [message("lookup_entities", {"query": "Workstation"})["tool_calls"][0]
                 for _ in range(65)]
        model = Mock(side_effect=[{"content": "", "tool_calls": calls}, message("submit_knowledge", b),
                                  message("finish_finalization", {"no_knowledge": False})])
        finalize_graph(self.graph, "chat", turns, "2026", model)
        self.assertFalse(any(len(m.get("tool_calls", [])) > 8 for m in model.call_args_list[-1].args[0]))
        self.assertTrue(self.graph.search("Workstation"))

    def test_existing_checkpoint_table_upgrades_without_data_loss(self):
        old_path = Path(self.tmp.name)/"old.db"
        with sqlite3.connect(old_path) as db:
            db.execute("CREATE TABLE finalized_chat(chat_id TEXT PRIMARY KEY, hashes TEXT NOT NULL)")
            db.execute("INSERT INTO finalized_chat VALUES ('legacy', '[]')")
        graph = KnowledgeGraph(old_path)
        with graph.connect() as db:
            self.assertEqual(tuple(db.execute("SELECT * FROM finalized_chat").fetchone()), ("legacy", "[]", "complete"))

    def test_json_fallback_can_repair_unknown_source(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        b = property_batch(1, 64, "unused")
        a = b["assertions"][0]
        for k in ("quote", "turn", "role"):
            a.pop(k)
        a["source_id"] = "s9"
        bad = json.dumps(b)
        a["source_id"] = "s1"
        model = Mock(side_effect=[{"content": bad}, {"content": json.dumps(b)}])
        finalize_graph(self.graph, "chat", turns, "2026", model)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(self.graph.search("Workstation")[0]["object"], 64)

    def test_failed_finalization_stays_pending_without_partial_graph(self):
        turns = [turn(1, "My Workstation has 64 GB RAM")]
        b = property_batch(1, 64, "Workstation has 64 GB RAM")
        model = Mock(side_effect=[message("submit_knowledge", b)] +
                     [message("unknown", {})]*3)
        with self.assertRaises(RuntimeError):
            finalize_graph(self.graph, "chat", turns, "2026", model)
        self.assertEqual(self.graph.lookup("Workstation"), [])
        self.assertEqual(self.graph.pending("chat", turns)[0], turns)
        model.side_effect = [message("submit_knowledge", b),
                             message("finish_finalization", {"no_knowledge": False})]
        finalize_graph(self.graph, "chat", turns, "2026", model)
        self.assertTrue(self.graph.search("Workstation"))

    def test_assistant_claim_not_allowed_to_replace_user_property(self):
        turns = [turn(1, "My workstation has 64 GB RAM", "It has 128 GB RAM")]
        b = property_batch(1, 128, "It has 128 GB RAM", replace=True)
        b["assertions"][0]["role"] = "assistant"
        with self.assertRaises(ValueError):
            validate_batch(b, turns)

    def test_trivial_chat_skips_extraction(self):
        model = Mock()
        turns = [turn(1, "thanks", "You're welcome")]
        finalize_graph(self.graph, "chat", turns, "2026", model)
        model.assert_not_called()
        self.assertFalse(self.graph.pending("chat", turns)[0])


class RetrievalTests(unittest.TestCase):
    def make(self):
        graph = Mock()
        graph.lookup.return_value = []
        graph.search.return_value = []
        manager = SimpleNamespace(graph=graph, rag_gate=Mock(), get_profile_summary=Mock(return_value="profile"),
            get_memory_candidates_detailed=Mock(return_value=[
                {"turn_id": "one", "chat_id": "past", "text": "old project decisions", "rrf": .1}]))
        manager.rag_gate.evaluate_basic.return_value = {"use_rag": True, "route": "memory"}
        bg = Mock()
        bg.rerank.return_value = [{"index": 0, "relevance_score": 9.0}]
        # Router tests isolate the graph retrieval implementation; real SQLite
        # traversal and fallback behavior have their own dedicated tests.
        traversal = patch("memory.layered_retrieval.GraphTraversal")
        mock = traversal.start()
        self.addCleanup(traversal.stop)
        mock.return_value.run.side_effect = lambda: graph.search.return_value
        return manager, bg, MemoryRetrievalController(manager, bg)

    def test_direct_and_working_skip_heavy_recall(self):
        for basic in ({"reason": "trivial_conversation"}, {"route":"current_context"}):
            manager, bg, controller = self.make()
            manager.rag_gate.evaluate_basic.return_value = basic
            r = controller.automatic("hello" if "reason" in basic else "explain this")
            self.assertFalse(r["history"])
            manager.get_memory_candidates_detailed.assert_not_called()
            bg.rerank.assert_not_called()

    def test_structured_lookup_bypasses_rerank(self):
        m, bg, c = self.make()
        m.graph.lookup.return_value = [{"score": 10}]
        m.graph.search.return_value = [{"kind": "property", "object": 128, "sources": []}]
        r = c.automatic("what is my Workstation RAM?")
        self.assertEqual(r["route"], "structured")
        self.assertIn("128", r["knowledge"])
        bg.rerank.assert_not_called()

    def test_shared_reranking_and_low_relevance(self):
        m, bg, c = self.make()
        self.assertTrue(c.automatic("recall old decisions")["history"])
        self.assertTrue(c.explicit("recall old decisions")["memories"])
        self.assertEqual(bg.rerank.call_count, 2)
        bg.rerank.return_value = [{"index": 0, "relevance_score": 1.0}]
        self.assertFalse(c.automatic("recall old decisions")["history"])
        bg.rerank.side_effect = RuntimeError("offline weights unavailable")
        self.assertEqual(c.explicit("recall old decisions")["selection_mode"], "rrf_fallback")

    def test_ettin_cutoff_and_index_mapping(self):
        m, bg, c = self.make()
        m.get_memory_candidates_detailed.return_value = [
            {"turn_id": "a", "chat_id": "past", "text": "duplicate", "rrf": .1},
            {"turn_id": "b", "chat_id": "past", "text": "duplicate", "rrf": .09},
        ]
        bg.rerank.return_value = [
            {"index": 1, "relevance_score": 8.0},
            {"index": 0, "relevance_score": 4.0},
        ]
        with patch.dict("os.environ", ASSISTANT_RERANK_THRESHOLD="8"):
            result = c.explicit("recall old decisions")
            self.assertEqual([r["turn_id"] for r in result["memories"]], ["b"])
            self.assertEqual(result["selection_mode"], "cpu_reranked")
        with patch.dict("os.environ", ASSISTANT_RERANK_THRESHOLD="9"):
            result = c.explicit("recall old decisions")
            self.assertFalse(result["memories"])
            self.assertEqual(result["selection_mode"], "cpu_reranked")
        bg.rerank.return_value = [{"index": 1, "relevance_score": float("nan")}]
        self.assertEqual(c.explicit("recall old decisions")["selection_mode"], "rrf_fallback")

    def test_real_gate_conservative_and_personal(self):
        gate = RAGGate()
        for q, expected in (
            ("Hello", "direct"),
            ("Implement a simple function", "direct"),
            ("What is a RAG pipeline?", "direct"),
            ("What is a university?", "direct"),
            ("what about this", "working"),
            ("What GPU do I have?", "structured"),
            ("What is my RAM capacity?", "structured"),
            ("What did we decide about the project?", "layered"),
            ("Use memory to find previous decisions", "deep_recall"),
        ):
            with self.subTest(query=q):
                result = gate.evaluate_basic(q)
                self.assertEqual(route_query(q, result).mode, expected)
        q = "What is Linux?"
        self.assertEqual(route_query(q, gate.evaluate_basic(q), entity_match=True).mode, "structured")

    def test_logs_score_and_outcome_without_raw_query_or_source(self):
        from contextlib import redirect_stdout
        from io import StringIO
        m, bg, c = self.make()
        m.rag_gate = RAGGate()
        out = StringIO()
        with redirect_stdout(out):
            r = c.automatic("Recall our PRIVATE_QUERY decisions")
        self.assertTrue(r["history"])
        log = out.getvalue()
        for field in ("[RAG GATE]", "memory=", "social=", "followup=", "reason=", "best_entity_score=",
                      "[RAG RRF]", "[RAG RERANK]", "threshold=5.00", "[RAG PACK]"):
            self.assertIn(field, log)
        self.assertNotIn("PRIVATE_QUERY", log)
        self.assertNotIn("old project decisions", log)

    def test_auto_gate_independent_of_tool_permission(self):
        for auto in (True, False):
            for explicit in (True, False):
                ctx = SimpleNamespace(extended_rag=auto, memory_access=explicit, cancel_event=threading.Event())
                self.assertEqual(recall_skip_reason(ctx), None if auto else "extended_rag_disabled")
                ctx.cancel_event.set()
                self.assertEqual(recall_skip_reason(ctx), "cancelled")

    def test_cpu_model_resident_independent_of_gpu(self):
        model, factory = Mock(), Mock()
        factory.return_value = model
        model.rerank.return_value = []
        bg = BackgroundModelManager(factory=factory)
        bg.rerank("q1", ["a"])
        bg.rerank("q2", ["b"])
        factory.assert_called_once()
        self.assertEqual(factory.call_args.kwargs["device"], "cpu")
        bg.close()
        model.release.assert_called_once()


class ParallelPreparationTests(unittest.IsolatedAsyncioTestCase):
    async def test_overlap_and_join(self):
        barrier = threading.Barrier(2, timeout=2)
        ctx = SimpleNamespace(cancel_event=threading.Event())
        def load():
            barrier.wait()
        def retrieve():
            barrier.wait()
            return {"memory": "ready"}
        self.assertEqual(await prepare_turn(ctx, load, retrieve), {"memory": "ready"})

    async def test_cancel_waits_for_physical_workers(self):
        ctx = SimpleNamespace(cancel_event=threading.Event())
        start, exited = threading.Event(), threading.Event()
        def load():
            start.set()
            ctx.cancel_event.wait(2)
            exited.set()
        task = asyncio.create_task(prepare_turn(ctx, load, lambda: {}))
        await asyncio.to_thread(start.wait, 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(exited.is_set())
        self.assertTrue(ctx.cancel_event.is_set())


if __name__ == "__main__":
    unittest.main()
