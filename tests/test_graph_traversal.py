import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from memory.graph_traversal import GraphTraversal, POLICIES, policy_for
from memory.knowledge_graph import KnowledgeGraph
from memory.graph_maintenance import discover
from memory.layered_retrieval import MemoryRetrievalController, RetrievalRoute


class TraversalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.graph = KnowledgeGraph(Path(self.tmp.name)/"graph.db")

    def add(self, chat, claims, date="2026", aliases=None):
        aliases = aliases or {}
        names = sorted({x for a in claims for x in (a[0], a[2] if a[1]=="relationship" else a[0])})
        batch = {"entities":[dict(id=n,name=n,type="project",aliases=aliases.get(n,[])) for n in names],
                 "assertions":[]}
        turns = []
        for i, (subject,kind,obj,predicate,*replace) in enumerate(claims):
            quote = f"{subject} {predicate} {obj} {' '.join(aliases.get(subject,[]))}"
            turns.append({"index":i,"turn":[{"role":"user","content":quote}]})
            row = dict(subject=subject,kind=kind,predicate=predicate,quote=quote,turn=i,role="user",confidence=.9)
            row["target" if kind=="relationship" else "value"] = obj
            if replace:
                row["replace"]=replace[0]
            batch["assertions"].append(row)
        self.graph.commit(chat,turns,[batch],date)

    def walk(self, query, route, **kw):
        # Explicit seed selection isolates traversal from the seed lookup.
        matches = [{"id":self.graph.lookup("Atlas")[0]["id"],"score":10}]
        engine = GraphTraversal(self.graph,query,route,matches=matches,**kw)
        return engine, engine.run()

    def chain(self):
        self.add("old", [
            ("Atlas","relationship","Deploy","deployment"),
            ("Deploy","relationship","Runner","deployment"),
            ("Runner","relationship","Target","deployment"),
            ("Target","relationship","Atlas","cycle"),
            ("Target","procedure","launch with service","deployment"),
            ("Runner","property","worker","deployment"),
            ("Deploy","property","container","deployment"),
            ("Atlas","property","root","version"),
            ("Atlas","relationship","Noise","unrelated"),
            ("Noise","property","irrelevant","unrelated"),
        ], aliases={"Atlas":["AtlasAlias"]})

    def test_policy_bounds_and_deeper_paths(self):
        self.chain()
        for mode, historical, procedural, max_hops in [
            ("structured",False,False,1),("layered",True,False,2),
            ("layered",False,True,3),("deep_recall",False,False,3)]:
            with self.subTest(mode=mode,historical=historical,procedural=procedural):
                route = RetrievalRoute(mode,True,True,procedural,historical)
                engine, rows = self.walk("Atlas deployment",route)
                self.assertLessEqual(max(r["graph_depth"] for r in rows),max_hops)
                self.assertLessEqual(engine.stats["candidates"],engine.policy.visits*64)
                objects = {r["object"] for r in rows}
                self.assertEqual("worker" in objects,max_hops>=2)
                self.assertEqual("launch with service" in objects,max_hops>=3)
                self.assertNotIn("irrelevant",objects)
                target = next((r for r in rows if r["object"]=="launch with service"),None)
                if target:
                    self.assertEqual(len(target["graph_path"]),3)
                    self.assertEqual(target["graph_path"][0]["subject"],"Atlas")
                    self.assertTrue(all(e["source"]["chat_id"]=="old" for e in target["graph_path"]))

    def test_exclusion_blocks_bridge_and_history_respects_corrections(self):
        self.add("bridge",[("Atlas","relationship","Deploy","deployment")])
        self.add("old",[("Atlas","property",32,"ram"),("Deploy","property","hidden","deployment")],"2025")
        self.add("new",[("Atlas","property",64,"ram",True)],"2026")
        route=RetrievalRoute("deep_recall",True,True)
        _, rows=self.walk("Atlas ram deployment", route,exclude_chat_id="bridge")
        self.assertEqual({r["object"] for r in rows},{64})
        _, rows=self.walk("Atlas ram deployment",RetrievalRoute("deep_recall",True,True,historical=True))
        self.assertEqual(next(r["status"] for r in rows if r["object"]==32),"historical")
        _, rows=self.walk("Atlas ram deployment",route,exclude_chat_id="new")
        self.assertIn(32,{r["object"] for r in rows})

    def test_cache_reused_and_stale_vectors_rejected(self):
        self.chain()
        discover(self.graph,{},lambda texts:[[1.,0.] for _ in texts],max_new=256)
        embed=Mock(return_value=[1.,0.])
        _, rows=self.walk("Atlas deployment",RetrievalRoute("deep_recall",True,True),embed=embed)
        embed.assert_called_once()
        self.assertTrue(rows)
        self.add("append",[("Deploy","property","new evidence","another")])
        # Change the recorded vector version explicitly to test invalidation
        # regardless of which first five claims form the cached context.
        with self.graph.connect() as db:
            db.execute("UPDATE maintenance_embedding SET version='outdated' WHERE id LIKE 'entity:%'")
        engine, rows=self.walk("Atlas deployment",RetrievalRoute("deep_recall",True,True),embed=embed)
        self.assertGreater(engine.stats["stale_vectors"],0)
        self.assertEqual(engine.stats["semantic_hits"],0)
        self.assertTrue(rows)

    def test_direct_route_no_graph_and_cancel(self):
        self.chain()
        embed=Mock()
        for route in (RetrievalRoute("direct"),RetrievalRoute("working")):
            _,rows=self.walk("Atlas deployment",route,embed=embed)
            self.assertEqual(rows,[])
        event=threading.Event(); event.set()
        _,rows=self.walk("Atlas deployment",RetrievalRoute("deep_recall",True,True),embed=embed,cancel=event)
        self.assertEqual(rows,[])
        embed.assert_not_called()

    def test_hub_and_fanout_with_duplicate_edges(self):
        self.add("hub", [("Atlas","relationship",f"Node{i}", "deployment") for i in range(25)] +
                 [("Atlas","relationship","Node0","deployment_alt")])
        engine, rows=self.walk("Atlas deployment",RetrievalRoute("deep_recall",True,True))
        self.assertLessEqual(engine.stats["candidates"],26+5*2)
        self.assertLessEqual(len(rows),20)
        self.assertEqual(len({r["id"] for r in rows}),len(rows))

    def test_precise_property_skips_neighbor_expansion(self):
        self.chain()
        engine, rows=self.walk("Atlas version",RetrievalRoute("structured",True))
        self.assertEqual(engine.stats["direct_sufficient"],1)
        self.assertEqual(engine.stats["max_depth"],0)
        self.assertEqual(rows[0]["object"],"root")

    def test_canonical_alias_and_sources(self):
        self.add("primary",[("Atlas","relationship","Deploy","deployment")],aliases={"Atlas":["AtlasAlias"]})
        self.add("alternate",[("Atlas2","property","artifact","deployment")])
        # Install a verified-equivalence fixture directly in the projection;
        # graph maintenance tests separately exercise Observer validation.
        with self.graph.connect() as db:
            ids={r["name"]:r["id"] for r in db.execute("SELECT id,name FROM entity")}
            db.execute("INSERT INTO maintenance_entity_map VALUES(?,?)",(ids["Atlas2"],ids["Atlas"]))
        matches=self.graph.lookup("Atlas2")
        self.assertEqual(matches[0]["id"],ids["Atlas"])
        route=RetrievalRoute("deep_recall",True,True)
        engine=GraphTraversal(self.graph,"Atlas2 deployment",route,matches=matches)
        rows=engine.run()
        row=next(r for r in rows if r["object"]=="artifact")
        self.assertEqual(row["subject"],"Atlas")
        self.assertEqual(row["sources"][0]["chat_id"],"alternate")

    def test_cancel_after_query_embedding(self):
        self.chain()
        discover(self.graph,{},lambda texts:[[1.,0.] for _ in texts],max_new=256)
        event=threading.Event()
        def embed(query):
            event.set()
            return [1,0]
        engine, rows=self.walk("Atlas deployment",RetrievalRoute("deep_recall",True,True),embed=embed,cancel=event)
        self.assertEqual(rows,[])
        self.assertEqual(engine.stats["candidates"],0)

    def test_fallback_and_candidate_cap(self):
        self.add("hub",[("Atlas","property",i,"ram") for i in range(65)],"2025")
        self.add("correction",[("Atlas","property",128,"ram",True)],"2026")
        engine, rows=self.walk("Atlas ram",RetrievalRoute("deep_recall",True,True))
        self.assertEqual(engine.stats["candidate_cap_hits"],1)
        self.assertEqual([r["object"] for r in rows],[128])
        manager=SimpleNamespace(graph=self.graph,rag_gate=Mock(),
            get_profile_summary=Mock(return_value=""),get_memory_candidates_detailed=Mock(return_value=[]))
        manager.rag_gate.evaluate_basic.return_value={"use_rag":True,"reason":"memory_intent"}
        controller=MemoryRetrievalController(manager,Mock())
        with patch.object(GraphTraversal,"run",side_effect=RuntimeError("fixture")):
            result=controller.explicit("Atlas ram")
        self.assertEqual(result["knowledge"][0]["object"],128)

    def test_real_controller_automatic_and_explicit(self):
        self.chain()
        manager=SimpleNamespace(graph=self.graph,rag_gate=Mock(),
            get_profile_summary=Mock(return_value=""),get_memory_candidates_detailed=Mock(return_value=[]))
        manager.rag_gate.evaluate_basic.return_value={"use_rag":True,"reason":"memory_intent"}
        controller=MemoryRetrievalController(manager,Mock())
        result=controller.automatic("Recall Atlas deployment")
        self.assertEqual(result["route"],"layered")
        self.assertTrue(json.loads(result["knowledge"]))
        result=controller.explicit("Atlas deployment")
        self.assertTrue(result["found"])
        self.assertLessEqual(result["estimated_tokens"],10000)
        self.assertTrue(any(r["graph_depth"]>=2 for r in result["knowledge"]))


if __name__=="__main__":
    unittest.main()
