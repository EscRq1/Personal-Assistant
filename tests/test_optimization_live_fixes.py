"""Regression coverage for the anomalies from Nano live smoke tests."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from resources.resource_monitor import Estimate, ResourceMonitor, InferenceSpan, profile_path
from adaptive_routing.task_cache import TaskKnowledgeCache, workspace_manifest
from tools.web_evidence import pack_web_batch


class LearningTests(unittest.TestCase):
    def test_cold_outlier_and_serialized_regime(self):
        stat = Estimate()
        for speed in [5521.953, 58.357, 66.286, 66.0, 67.0]:
            stat.add(speed)
        self.assertAlmostEqual(stat.mean, 66.286)
        self.assertEqual(stat.summary()["max"], 5521.953)
        for i in range(3):
            stat = Estimate(stat.state())
            stat.add(130)
            self.assertEqual(stat.streak, i+1)
        self.assertGreater(stat.mean, 95)

    def test_legacy_profile_migrates_only_incompatible_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = ("Nano", "strata", "config")
            old = {"n": 5, "mean": 1156, "var": 1000, "low": 58, "high": 5522,
                   "tail": [5522, 58, 66, 65, 67]}
            other = {"n": 5, "mean": 45, "var": 0, "tail": [45]*5}
            path = profile_path(root, "Nano")
            path.write_text(json.dumps({"model_name":"Nano","configurations":{"config":
                {"engine":"strata","series":{"inference.delivery_tps|ok|main:peak=1:ctx=8192":old,
                    "web.pack_s|ok|all": other, "tool.test_s|ok|all":other}}}}))
            mon = ResourceMonitor(root)
            mon.process(("loaded", identity))
            series = mon.profiles["Nano"]["configurations"]["config"]["series"]
            self.assertEqual(set(series), {"tool.test_s|ok|all"})
            self.assertEqual(series["tool.test_s|ok|all"]["mean"], 45)
            mon.flush()
            persisted = json.loads(path.read_text())
            self.assertEqual(set(persisted["configurations"]["config"]["series"]), set(series))

    def test_burst_not_used_as_delivery_rate(self):
        monitor = SimpleNamespace(enqueue=lambda event: events.append(event))
        identity = ("Nano", "strata", "config")
        events = []
        # Requests take 20 seconds, but the three deltas arrive within 10ms.
        with patch("resources.resource_monitor.time.monotonic", side_effect=[0, 19,19.005,19.01,20]):
            span = InferenceSpan(monitor, identity, "main", "gpu")
            for _ in range(3):
                span.observe({"choices":[{"delta":{"content":"a"}}]})
            span.observe({"usage":{"completion_tokens":1000}})
            span.end()
        self.assertIsNone(events[-1][1]["delivery_tps"])
        self.assertEqual(events[-1][1]["end_to_end_tps"], 50)

    def test_stable_delivery_conservative_not_native_decode(self):
        events = []
        with patch("resources.resource_monitor.time.monotonic", side_effect=[0, 2, 8, 18, 20]):
            span = InferenceSpan(SimpleNamespace(enqueue=events.append), ("Nano","strata","a"), "main","gpu")
            for _ in range(3):
                span.observe({"choices":[{"delta":{"content":"a"}}]})
            span.observe({"usage":{"completion_tokens":1000}})
            span.end()
        self.assertEqual(events[-1][1]["delivery_tps"], 50)
        self.assertIsNone(events[-1][1]["decode_tps"])


class FinalManifestTests(unittest.TestCase):
    def test_observation_vs_final_byte_baseline_and_restart(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ws = root / "workspace"
            ws.mkdir()
            (ws / "a.py").write_text("initial")
            cache = TaskKnowledgeCache(root / "state")
            cache.append("chat","old","w","symbols",{"name":"A"},["a.py"],ws,historical=True)
            (ws / "a.py").write_text("final")
            (ws / "b.py").write_text("new")
            (ws / "link").symlink_to("/etc/passwd")
            cache.finish("chat","old","completed","done")
            self.assertTrue(cache.capture_final("chat","old",SimpleNamespace(id="w",workspace=ws),
                                               "completed",[{"name":"test","status":"passed"}]))
            cache = TaskKnowledgeCache(root / "state")
            report = cache.inspect("chat","new","w",ws,max_tokens=4000)
            manifest = report["final_manifests"][0]
            self.assertEqual(manifest["file_status"]["a.py"],"unchanged")
            self.assertEqual(manifest["file_status"]["b.py"],"unchanged")
            self.assertEqual(manifest["file_status"]["link"],"unverified")
            self.assertEqual(report["observations"][0]["file_status"]["a.py"],"changed")
            self.assertEqual(manifest["verification_at_completion"][0]["status"],"passed")
            (ws / "b.py").write_text("modified")
            self.assertEqual(cache.inspect("chat","new","w",ws,max_tokens=4000)["final_manifests"][0]["file_status"]["b.py"],"changed")
            self.assertFalse(cache.inspect("other","new","w",ws)["final_manifests"])
            self.assertFalse(cache.inspect("chat","new","other",ws)["final_manifests"])
            self.assertLessEqual(__import__("tools.estimate_tokens", fromlist=["estimate_tokens"]).estimate_tokens(cache.inspect("chat","new","w",ws,max_tokens=256)),256)

    def test_bounded_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i in range(5):
                (root/f"{i}.py").write_text("data")
            with patch("adaptive_routing.task_cache.MAX_MANIFEST_FILES", 2):
                m = workspace_manifest(root)
            self.assertEqual(len(m["files"]),2)
            self.assertTrue(m["truncated"])


class EvidenceTimingTests(unittest.TestCase):
    def test_only_real_packing_measured(self):
        def row(text):
            return {"name":"web_call","content":json.dumps({"query":"fruit","evidence":[{"url":"https://example.com","text":text}]})}
        with patch("tools.web_evidence.resource_monitor.report") as report:
            pack_web_batch([{"name":"sandbox_exec","content":"irrelevant"}],None)
            report.assert_not_called()
            pack_web_batch([row("small")],None)
            self.assertEqual(report.call_args.args[0],"web.pack_skipped_s")
            pack_web_batch([row("fruit "*10000)],SimpleNamespace(rerank=lambda *a,**k: []))
            self.assertEqual(report.call_args.args[0],"web.pack_s")
