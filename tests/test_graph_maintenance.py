"""SQLite-backed maintenance and adaptive retrieval regressions (no live LLM)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from memory.knowledge_graph import KnowledgeGraph, key, normalize
from memory.chat_finalization import process_pending_graphs
import threading
from memory.graph_maintenance import (
    discover, pending_reviews, apply_decisions, resolve_pending_graphs,
    profile_redundant_ids, _groups,
)
from memory.layered_retrieval import (
    RetrievalRoute, adaptive_budget, unique_episodes, _pack_adaptive, MemoryRetrievalController,
)


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "graph.db"
        self.graph = KnowledgeGraph(self.path)

    def add(self, chat, name, value, *, entity_type="project", predicate="storage",
            kind="property", turn=1, observed="2026-01-01", replace=False, alias=None):
        quote = f"{name}: {value}" + (f" ({alias})" if alias else "")
        self.graph.commit(chat, [{"index":turn,"turn":[{"role":"user","content":quote}]}],
            [{"entities":[{"id":"x","name":name,"type":entity_type,
                           "aliases":[alias] if alias else []}],
              "assertions":[{"subject":"x","predicate":predicate,"kind":kind,"value":value,
                             "turn":turn,"role":"user","quote":quote,"replace":replace}]}], observed)
        return key(entity_type, normalize(name))

    def rows(self, table):
        with self.graph.connect() as db:
            return [dict(r) for r in db.execute(f"SELECT * FROM {table}")]

    def review(self, kind, decision, profile=None):
        rows = [r for r in pending_reviews(self.graph, profile or {}, 100) if r["kind"] == kind]
        self.assertTrue(rows)
        result = apply_decisions(self.graph, profile or {}, rows,
            [{"id":r["id"],"decision":decision,"reason":"Scripted semantic decision"} for r in rows])
        self.assertEqual(result, len(rows))
        return rows

    def test_queue_is_durable_no_observer_on_commit_and_distinct_reopens(self):
        self.add("a","Personal Assistant","SQLite")
        self.add("b","Personal-Assistant","SQLite")
        self.assertEqual(len(self.rows("maintenance_review")), 0)
        self.assertEqual(len([r for r in self.rows("maintenance_record") if r["notProcessed"]]), 4)
        discover(self.graph, {})
        queued = self.rows("maintenance_review_status")
        self.assertEqual(len([r for r in queued if r["kind"]=="entity"]), 1)
        self.assertTrue(queued[0]["notProcessed"])
        self.graph = KnowledgeGraph(self.path)  # restart before Observer runs
        self.review("entity", "distinct")
        discover(self.graph, {})
        self.assertFalse(pending_reviews(self.graph, {}, 100))
        self.assertFalse(self.rows("maintenance_review_status")[0]["notProcessed"])
        # Repeat identical data: do not reopen a reviewed pair.
        self.add("a","Personal Assistant","SQLite")
        self.assertFalse(self.rows("maintenance_review_status")[0]["notProcessed"])
        # New source-backed claim on one entity invalidates only the pair.
        self.add("c","Personal Assistant","Python",predicate="language")
        self.assertTrue(self.rows("maintenance_review_status")[0]["notProcessed"])
        self.assertEqual(len(pending_reviews(self.graph, {}, 100)), 1)

    def test_equivalence_projection_preserves_sources_and_alias_navigation(self):
        a = self.add("a","Personal Assistant","SQLite")
        b = self.add("b","Personal-Assistant","SQLite",alias="PApp")
        discover(self.graph, {})
        self.review("entity", "equivalent")
        self.assertEqual(len(self.rows("entity")), 2)
        self.assertEqual(len(self.rows("assertion")), 2)
        self.assertEqual(len(self.rows("support")), 2)
        stats = self.graph.browse_entities()["stats"]
        self.assertEqual((stats["entities"],stats["assertions"],stats["raw_entities"]), (1,1,2))
        self.assertEqual(self.graph.lookup("Personal-Assistant")[0]["id"], min(a,b))
        self.assertEqual(self.graph.lookup("Personal Assistant")[0]["id"], min(a,b))
        detail = self.graph.entity_details(max(a,b))
        self.assertEqual(detail["entity"]["id"], min(a,b))
        self.assertEqual({s["chat_id"] for s in detail["assertions"][0]["sources"]}, {"a","b"})
        # Removal of one source invalidates the pair without erasing the other.
        self.graph.delete_chat("a")
        self.assertEqual(len(self.rows("entity")), 1)
        self.assertEqual(len(self.rows("support")), 1)
        self.assertFalse(self.rows("maintenance_review"))
        self.assertEqual(self.graph.entity_details(b)["assertions"][0]["sources"][0]["chat_id"], "b")

    def test_semantic_candidate_and_embedding_cache_survives_restart(self):
        self.add("a","Capstone project","SQLite")
        self.add("b","Desktop companion","SQLite")
        embed = Mock(side_effect=lambda texts: [np.array([1., 0.]) for _ in texts])
        discover(self.graph, {}, embed)
        calls = embed.call_count
        self.assertTrue(any(r["kind"]=="entity" for r in pending_reviews(self.graph,{},100)))
        self.review("entity","distinct")
        self.graph = KnowledgeGraph(self.path)
        discover(self.graph, {}, embed)
        self.assertEqual(embed.call_count, calls)
        self.assertFalse(pending_reviews(self.graph,{},100))

    def test_assertion_equivalence_keeps_both_original_records(self):
        self.add("a","Tools","Run tests via Python unittest",kind="procedure",predicate="test")
        self.add("b","Tools","Run tests with Python unittest",kind="procedure",predicate="test")
        discover(self.graph, {})
        self.review("assertion","equivalent")
        results = self.graph.search("Tools")
        self.assertEqual(len(results), 1)
        self.assertEqual({s["chat_id"] for s in results[0]["sources"]}, {"a","b"})
        self.assertEqual(len(self.rows("assertion")),2)

    def test_numeric_conflict_not_consolidated(self):
        self.add("a","Workstation","64 GB",entity_type="hardware",predicate="ram")
        self.add("b","Workstation","128 GB",entity_type="hardware",predicate="ram",
                 replace=True,observed="2026-02-01")
        embed = lambda texts: [np.array([1.,0.]) for _ in texts]
        discover(self.graph,{},embed)
        self.assertFalse(any(r["kind"]=="assertion" for r in self.rows("maintenance_review")))
        self.assertEqual(len(self.graph.search("Workstation",history=True)),2)
        self.assertEqual(self.graph.search("Workstation")[0]["object"],"128 GB")

    def test_profile_overlap_valid_only_for_current_value(self):
        self.add("a","User","Ilya",entity_type="person",predicate="name")
        profile = {"Name":{"value":"Ilya"}}
        discover(self.graph,profile)
        self.review("profile","equivalent",profile)
        assertion = self.graph.search("User")[0]
        self.assertEqual(profile_redundant_ids(self.graph,profile),{assertion["id"]})
        self.assertEqual(profile_redundant_ids(self.graph,{"Name":{"value":"Alex"}}),set())
        manager = SimpleNamespace(graph=self.graph, profile_cache=profile,
             rag_gate=Mock(),get_profile_summary=Mock(return_value="Name: Ilya"),
             get_memory_candidates_detailed=Mock(return_value=[]))
        manager.rag_gate.evaluate_basic.return_value = {"reason":"personal_profile_topic"}
        controller = MemoryRetrievalController(manager,Mock())
        self.assertEqual(controller.automatic("User name")["knowledge"],"")
        self.assertTrue(controller.explicit("User name")["knowledge"])
        self.assertTrue(controller.automatic("previous User name")["knowledge"])
        discover(self.graph,{"Name":{"value":"Alex"}})
        self.assertTrue(self.rows("maintenance_review_status")[0]["notProcessed"])

    def test_failed_or_stale_observer_decisions_remain_pending(self):
        self.add("a","Personal Assistant","SQLite")
        self.add("b","Personal-Assistant","SQLite")
        def fail(*args):
            raise RuntimeError("interrupted")
        with self.assertLogs(level="ERROR"):
            result = resolve_pending_graphs(self.graph,{},fail,max_reviews=4)
        self.assertEqual(result["pending"],1)
        self.graph = KnowledgeGraph(self.path)
        batch = pending_reviews(self.graph,{},4)
        self.add("c","Personal Assistant","Python",predicate="language")
        self.assertEqual(apply_decisions(self.graph,{},batch,[{"id":batch[0]["id"],
                            "decision":"equivalent","reason":"stale"}]),0)
        self.assertEqual(len(self.rows("maintenance_entity_map")),0)
        def success(messages, tools):
            self.assertEqual(tools[0]["function"]["name"],"resolve_redundancy")
            pairs = json.loads(messages[-1]["content"])
            return {"tool_calls":[{"function":{"name":"resolve_redundancy","arguments":json.dumps({
                "decisions":[{"id":r["id"],"decision":"equivalent","reason":"same project"} for r in pairs]})}}]}
        result = resolve_pending_graphs(self.graph,{},success,max_reviews=4)
        self.assertEqual(result["accepted"],1)
        self.assertEqual(result["pending"],0)
        self.assertEqual(self.graph.browse_entities()["stats"]["entities"],1)

    def test_shutdown_runner_and_bounded_embedding_backlog(self):
        self.add("a","Personal Assistant","SQLite")
        self.add("b","Personal-Assistant","SQLite")
        embed = Mock(side_effect=lambda texts: [np.array([1.,0.]) for _ in texts])
        discover(self.graph,{},embed,max_new=1)
        self.assertEqual(sum(len(c.args[0]) for c in embed.call_args_list),1)
        self.assertEqual(sum(r["notProcessed"] for r in self.rows("maintenance_record")),3)
        self.graph = KnowledgeGraph(self.path)
        # The separate runner uses an existing embedding provider and Observer,
        # regardless of the absence of any defer_observer run setting.
        model = Mock(side_effect=lambda **kw: [np.array([1.,0.]) for _ in kw["input"]])
        def complete(messages, tools):
            pairs = json.loads(messages[-1]["content"])
            return {"content":json.dumps({"decisions":[{"id":r["id"], "decision":"distinct",
                          "reason":"different projects"} for r in pairs]})}
        assistant = SimpleNamespace(finalize_lock=threading.RLock(),
            memory=SimpleNamespace(graph=self.graph,profile_cache={}),
            llm=SimpleNamespace(graph_observer_completion=Mock(side_effect=complete)))
        result = process_pending_graphs(assistant,embed_factory=lambda:model)
        self.assertEqual(result["pending"],0)
        self.assertEqual(result["scan_pending"],0)
        self.assertEqual(sum(len(c.kwargs["input"]) for c in model.call_args_list),3)
        assistant.llm.graph_observer_completion.assert_called_once()

    def test_fabricated_decision_not_admitted(self):
        self.add("a","Personal Assistant","SQLite")
        self.add("b","Personal-Assistant","SQLite")
        discover(self.graph,{})
        batch = pending_reviews(self.graph,{},4)
        self.assertEqual(apply_decisions(self.graph,{},batch,[
            {"id":"invented","decision":"equivalent","reason":"invalid"},
            {"id":batch[0]["id"],"decision":"delete","reason":"invalid"},
        ]),0)
        self.assertTrue(self.rows("maintenance_review_status")[0]["notProcessed"])
        self.assertFalse(self.rows("maintenance_entity_map"))

    def test_transitive_negative_constraint(self):
        g = _groups(["a","b","c"], [("a","b"),("b","c")],[("a","c")])
        self.assertEqual(g["a"],g["b"])
        self.assertNotEqual(g["a"],g["c"])


class AdaptivePackingTests(unittest.TestCase):
    def test_route_budgets_and_total_bounds(self):
        facts = [{"kind":"property","subject":"A","predicate":str(i),"object":"fact "*90}
                 for i in range(20)] + [{"kind":"procedure","subject":"A","predicate":str(i),"object":"steps "*80}
                 for i in range(10)]
        episodes = [{"text":f"User: {i} "+"x "*1000, "chat_id":"c"} for i in range(15)]
        budgets = []
        for route in (RetrievalRoute("direct"),RetrievalRoute("personal",True),
                      RetrievalRoute("structured",True),RetrievalRoute("layered",True,True),
                      RetrievalRoute("layered",True,True,False,True),RetrievalRoute("deep_recall",True,True)):
            budget = adaptive_budget(route,facts,episodes if route.episodic else [])
            budgets.append(budget.total)
            result = _pack_adaptive(budget,facts,episodes if route.episodic else [],historical=route.historical)
            self.assertLessEqual(result[1]+result[3]+result[5],budget.total)
            self.assertLessEqual(len(result[4]),6)
        self.assertEqual(budgets,sorted(budgets))
        self.assertEqual(budgets[0],0)

    def test_exact_source_and_episode_dedup_without_dropping_extra_text(self):
        knowledge = [{"sources":[{"chat_id":"c","role":"user","quote":"I use SQLite"}]}]
        episodes = [{"chat_id":"c","text":"User: I use SQLite"},
                    {"chat_id":"c","text":"User: I use SQLite\nAssistant: Here is a new solution"},
                    {"chat_id":"other","text":"User: I use SQLite"},
                    {"chat_id":"other2","text":"User: I use SQLite"}]
        kept, removed = unique_episodes(episodes,knowledge)
        self.assertEqual(removed,2)
        self.assertIn("new solution",kept[0]["text"])
        self.assertEqual(kept[1]["chat_id"],"other")
        self.assertEqual(unique_episodes(episodes,knowledge,historical=True),(episodes,0))


if __name__ == "__main__":
    unittest.main()
