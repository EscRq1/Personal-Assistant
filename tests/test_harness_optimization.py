"""Deterministic regression coverage without GPU models or network."""
import importlib.util
import json
import types
from contextvars import ContextVar
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from resources.resource_monitor import Estimate, ResourceMonitor, profile_path, context_bucket
from adaptive_routing.task_cache import TaskKnowledgeCache, file_hash
from adaptive_routing.agent_control import AgentControl
from tools.web_evidence import pack_web_batch
from tools.estimate_tokens import estimate_tokens


class MonitorTests(unittest.TestCase):
    def test_learning_warmup_outlier_and_sustained_change(self):
        stat = Estimate()
        for _ in range(5):
            stat.add(45)
        stat.add(50)
        self.assertAlmostEqual(stat.mean, 46)
        stat.add(5000)
        self.assertLess(stat.mean, 60)
        self.assertEqual(stat.summary()["max"], 5000)
        for _ in range(8):
            stat.add(100)
        self.assertGreater(stat.mean, 85)
        self.assertEqual(Estimate(stat.state()).summary(), stat.summary())

    def test_report_queue_and_shutdown_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            monitor = ResourceMonitor(d, sampler=SimpleNamespace(sample=lambda: {"cpu_pct": 1}))
            identity = ("Model / A", "engine", "profile1")
            monitor.start()
            producers = [threading.Thread(target=lambda: [monitor.report("tool.test_s", 45, identity=identity) for _ in range(20)])
                         for _ in range(4)]
            for thread in producers: thread.start()
            for thread in producers: thread.join()
            monitor.report("tool.test_s", 50, identity=identity)
            monitor.report("tool.test_s", 500, identity=identity, outcome="failed")
            monitor.enqueue(("loaded", identity))
            monitor.close()
            path = profile_path(Path(d), identity[0])
            data = json.loads(path.read_text())
            self.assertEqual(data["model_name"], identity[0])
            series = data["configurations"]["profile1"]["series"]
            self.assertEqual(series["tool.test_s|ok|all"]["n"], 81)
            self.assertAlmostEqual(series["tool.test_s|ok|all"]["mean"], 46)
            self.assertEqual(series["tool.test_s|failed|all"]["mean"], 500)
            self.assertNotEqual(path, profile_path(Path(d), "Model _ A"))
            other = ResourceMonitor(d)
            other.process(("loaded", identity))
            self.assertEqual(other.status("tools")["measurements"]["tool.test_s|ok|all"]["samples"], 81)

    def test_inflight_identity_and_comparable_concurrency(self):
        with tempfile.TemporaryDirectory() as d:
            monitor = ResourceMonitor(d)
            a, b = ("alpha", "test", "a"), ("beta", "test", "b")
            monitor.process(("loaded", a))
            for count, speed in [(1, 40), (2, 20)]:
                for _ in range(5):
                    spans = [monitor.begin_inference(a, "main") for _ in range(count)]
                    monitor.drain()
                    for span in spans:
                        span.observe({"usage": {"prompt_tokens": 6000, "completion_tokens": 100},
                                      "timings": {"predicted_n": 100, "predicted_ms": 100000/speed}})
                        span.end()
                    monitor.drain()
            self.assertEqual(monitor.status()["comparisons"][0]["per_session_ratio"], .5)
            span = monitor.begin_inference(a, "main")
            monitor.enqueue(("loaded", b))
            span.end()
            monitor.drain()
            self.assertEqual(monitor.status()["model"], "beta")
            self.assertFalse(monitor.status()["measurements"])
            monitor.process(("loaded", a))
            keys = monitor.profiles["alpha"]["configurations"]["a"]["series"]
            self.assertFalse(any(k.startswith("inference.cached_tokens") for k in keys))
            self.assertEqual(context_bucket(None), "unknown")
            self.assertTrue(monitor.status()["advisory_only"])

    def test_no_model_load_for_idle_probe(self):
        class Router:
            name = "test"
            def running(self): return False
            def start(self): raise AssertionError("monitor must not start engine")
        monitor = ResourceMonitor()
        monitor.router = Router()
        monitor._probe()
        self.assertIsNone(monitor.status()["model"])


class CacheTests(unittest.TestCase):
    def test_scopes_persistence_dirty_file_and_worker_read(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ws = root / "workspace"
            ws.mkdir()
            (ws / "a.py").write_text("abc")
            cache = TaskKnowledgeCache(root / "cache")
            cache.append("chat", "prev", "w", "symbols", {"name": "A"}, ["a.py"], ws)
            cache.finish("chat", "prev", "completed", "done")
            cache.append("chat", "now", "w", "symbols", {"name": "B"}, ["a.py"], ws)
            cache = TaskKnowledgeCache(root / "cache")
            report = cache.inspect("chat", "now", "w", ws)
            self.assertEqual(report["observations"][0]["info"]["name"], "A")
            self.assertEqual(report["observations"][0]["file_status"]["a.py"], "unchanged")
            (ws / "a.py").write_text("def")
            report = cache.inspect("chat", "now", "w", ws)
            self.assertEqual(report["observations"][0]["file_status"]["a.py"], "changed")
            self.assertFalse(report["observations"][0]["current"])
            self.assertEqual(len(cache.inspect("chat", "now", "fork", ws, include_current=True, parent_workspace="w")["observations"]), 2)
            self.assertFalse(cache.inspect("other", "now", "w", ws)["observations"])
            self.assertFalse(cache.inspect("chat", "now", "other-w", ws)["observations"])
            cache.rebind("chat", "saved")
            self.assertTrue(cache.inspect("saved", "now", "w", ws)["observations"])
            cache.delete("saved")
            self.assertFalse(cache.inspect("saved", "now", "w", ws)["observations"])

    def test_reject_symlinks_and_outside_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "file").write_text("private")
            (root / "link").symlink_to(root / "file")
            self.assertIsNone(file_hash(root, "link", [100]))
            self.assertIsNone(file_hash(root, "../file", [100]))
            self.assertIsNone(file_hash(root, "/etc/passwd", [100]))
            self.assertIsNotNone(file_hash(root, "file", [100]))


class EvidenceTests(unittest.TestCase):
    def test_small_unchanged_large_bounded_order_and_fallback(self):
        class Reranker:
            def rerank(self, *args, **kwargs):
                raise RuntimeError("test fallback")
        def row(i, text):
            return dict(name="web_call", tool_call_id=str(i), content=json.dumps(
                {"query": "fruit", "evidence": [{"url": "https://example.com", "text": text}]}))
        small = [row(1, "fruit")]
        self.assertIs(pack_web_batch(small, Reranker()), small)
        batch = [row(1, "fruit " * 7500), {"name":"sandbox_exec", "content":"unchanged"}, row(2, "apple fruit " * 4000)]
        packed = pack_web_batch(batch, Reranker())
        self.assertEqual([r.get("tool_call_id") for r in packed], ["1", None, "2"])
        self.assertEqual(packed[1], batch[1])
        data = [json.loads(packed[i]["content"]) for i in (0, 2)]
        self.assertTrue(all(r["packed"] and r["evidence"] and r["ranking"] == "lexical" for r in data))
        self.assertLessEqual(sum(estimate_tokens(r) for r in data), 4096)
        self.assertTrue(all(p["url"] == "https://example.com" for r in data for p in r["evidence"]))


class ParallelTests(unittest.TestCase):
    def test_order_context_and_serial_barrier(self):
        # Load the actual executor with only its optional UI/registry imports
        # replaced; no external runtime dependencies are required for this test.
        source = Path(__file__).resolve().parents[1] / "assistant/src/tools/execute.py"
        spec = importlib.util.spec_from_file_location("tools._optimization_exec_test", source)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"colorama": types.SimpleNamespace(Fore=types.SimpleNamespace()),
                                      "tools.tool_registry": types.SimpleNamespace(get_tool=lambda _: None)}):
            spec.loader.exec_module(module)
        context = ContextVar("test_context", default=None)
        token = context.set("request")
        barrier = threading.Barrier(2, timeout=2)
        completed = []
        def execute(call):
            self.assertEqual(context.get(), "request")
            ident = call["id"]
            if ident in ("a", "b"):
                barrier.wait()
            if ident == "write":
                self.assertEqual(set(completed), {"a", "b"})
            if ident == "c":
                self.assertIn("write", completed)
            completed.append(ident)
            return ident
        module.execute_tool_call = execute
        try:
            calls = [{"id": ident, "function": {"name": name}} for ident, name in
                     [("a","web_call"), ("b","memory_call"), ("write","sandbox_exec"), ("c","web_call")]]
            with patch.object(module.resource_monitor, "report") as report:
                self.assertEqual(module.execute_tool_calls(calls), ["a","b","write","c"])
            metrics = {r.args[0]: r.args[1] for r in report.call_args_list if r.args[0].startswith("tool.parallel_reads.")}
            self.assertEqual(metrics["tool.parallel_reads.peak"], 2)
            self.assertGreater(metrics["tool.parallel_reads.overlap_s"], 0)
            self.assertGreaterEqual(metrics["tool.parallel_reads.wall_s"], metrics["tool.parallel_reads.overlap_s"])
        finally:
            context.reset(token)


class AdaptiveTests(unittest.TestCase):
    def test_near_limit_boost_is_bounded_and_not_compounding(self):
        control = AgentControl("Implement module")
        control.control("begin_task", {"objective":"Implement module", "success_criteria":["works"],
                         "steps":[{"id":"impl","title":"Implement","phase":"implement","priority":0},
                                  {"id":"final","title":"Deliver","phase":"finalize","priority":3}]})
        stage = control.active_stage()
        control.begin_round()
        base = control.decision("high", 8192)["thinking_budget_tokens"]
        stage["calls"] = stage["budget"] - 3
        near = control.decision("high", 8192)["thinking_budget_tokens"]
        self.assertEqual(near, int(base * 1.2))
        self.assertEqual(control.decision("high", 8192)["thinking_budget_tokens"], near)
        self.assertLessEqual(control.decision("high", 8192, remaining_tokens=2000)["thinking_budget_tokens"], 1000)
        stage["calls"] = stage["budget"]
        self.assertEqual(control.decision("high", 8192)["thinking_budget_tokens"], base)


if __name__ == "__main__":
    unittest.main()
