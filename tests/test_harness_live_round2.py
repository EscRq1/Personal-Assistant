import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl, TaskArgumentError, TASK_TOOLS
from resources.generation_health import StreamHealth
from resources.resource_monitor import ResourceMonitor, REPORT_SERIES

def start(acceptance=None):
    c = AgentControl("Implement scheduler")
    args = {"objective": "Implement scheduler", "success_criteria": ["verified"],
            "steps": [{"id":"write","title":"Implement","phase":"implement","priority":0},
                      {"id":"finish","title":"Deliver","phase":"finalize","priority":3}]}
    if acceptance is not None:
        args["acceptance"] = acceptance
    c.control("begin_task", args)
    return c

def execute(c, ident, success=True):
    a = {"stage_id":c.active_stage()["id"],"summary":"work","command":"echo ok"}
    c.charge_stage_calls([{"id":ident,"function":{"name":"sandbox_exec","arguments":json.dumps(a)}}], {"sandbox_exec"})
    c.observe("sandbox_exec", ident, a, {"exit_code":0 if success else 1})

class CompletionTests(unittest.TestCase):
    def test_alias_resolves_real_receipt_not_fabricated(self):
        c = start()
        execute(c,"real")
        self.assertIn("real", c.stage_notice())
        args = {"stage_id":"write","summary":"done"}
        with self.assertRaises(TaskArgumentError):
            c.control("marked_current_stage_done", args | {"evidence_ids":["bogus"]})
        with self.assertRaises(TaskArgumentError):
            c.control("marked_current_stage_done", args)
        c.control("marked_current_stage_done", args | {"evidence_ids":["latest_successful"]})
        self.assertEqual(c.stages[0]["completion_verification"]["evidence_ids"], ["real"])
        self.assertEqual(c.active_stage()["id"], "finish")
    def test_latest_failure_cannot_resolve(self):
        c = start()
        execute(c,"ok")
        execute(c,"failed",False)
        with self.assertRaises(ValueError):
            c.control("marked_current_stage_done", {"stage_id":"write","summary":"done","evidence_ids":["latest_successful"]})
        self.assertEqual(c.active_stage()["id"],"write")
    def test_argument_errors_pause_not_advance(self):
        c = start()
        for i in range(5):
            c.reject_stage_attempt("wrong metadata", argument_error=True)
            c.observe("sandbox_exec", str(i), {}, {"status":"not_executed","error":"task_argument_error"})
            c.enforce_stage_limit()
        self.assertEqual(c.task_status,"paused")
        self.assertEqual(c.stages[0]["calls"],0)
        self.assertEqual(c.stages[0]["status"],"active")
        self.assertEqual(c.stages[0]["rejections"],0)
        c.revised("Please resume")
        self.assertEqual(c.active_stage()["argument_rejections"],0)
    def test_partial_task_checks_do_not_promote(self):
        c = start()
        c.acceptance = [{"type":"command"}]
        c.control("marked_current_stage_partial", {"stage_id":"write","summary":"unfinished"})
        c.control("marked_current_stage_done", {"stage_id":"finish","summary":"done","evidence_ids":[]})
        self.assertEqual(c.task_status,"checking")
        c.apply_verification([{"status":"passed"}])
        self.assertEqual(c.task_status,"partial")
        self.assertTrue(c.completion["acceptance_checks_passed"])
    def test_diagnostic_budget_only_on_non_task(self):
        c = AgentControl("Analyze the workstation and provide a report")
        c.begin_round()
        c.observe("resource_status","r",{"scope":"all"},{"measurements":{"a":1}})
        self.assertLessEqual(c._budget(False,None),1536)
    def test_dag_fan_in_alias_uses_only_current_attempt(self):
        c = AgentControl("Build project")
        def node(ident, stage, predecessors=()):
            return {"id":ident, "stage":stage, "task":ident, "flags":
                    ["backend_implementation" if stage=="implementation" else "delivery"],
                    "complexity":"low", "importance":"high", "predecessors":list(predecessors)}
        c.control("begin_task", {"objective":"Build project", "success_criteria":["done"], "dag":{
            "stages":[{"id":"implementation","title":"Implement","phase":"implement","priority":0},
                      {"id":"delivery","title":"Deliver","phase":"finalize","priority":3}],
            "nodes":[node("a","implementation"),node("b","implementation"),node("delivery","delivery",["a","b"])]}})
        c.enforce_stage_limit()
        for ident in ("a","b"):
            self.assertEqual(c.active_dag_node().id, ident)
            execute(c, "receipt-"+ident)
            args = {"stage_id":"implementation","node_id":ident,"summary":"done","evidence_ids":["latest_successful"]}
            if ident == "b":
                with self.assertRaises(TaskArgumentError):
                    c.control("marked_current_stage_done", args | {"evidence_ids":["receipt-a"]})
            c.control("marked_current_stage_done", args)
            self.assertEqual(c.dag.node(ident).result["evidence_ids"],["receipt-"+ident])
        c.enforce_stage_limit()
        self.assertEqual(c.active_dag_node().id, "delivery")
        self.assertEqual(c.dag.retry_used,0)

    def test_static_completion_schema(self):
        c = start()
        before = json.dumps(c.prompt_tools(TASK_TOOLS))
        execute(c,"r")
        c.control("marked_current_stage_done", {"stage_id":"write","summary":"done","evidence_ids":["latest_successful"]})
        self.assertEqual(before,json.dumps(c.prompt_tools(TASK_TOOLS)))

class HealthTests(unittest.TestCase):
    def test_loop_across_stream_chunks(self):
        h=StreamHealth()
        result=None
        for _ in range(100):
            result=h.feed("repeat this nonsense ")
            if result: break
        self.assertEqual(result,"sustained_repeated_text")
    def test_normal_code_and_multilingual(self):
        h=StreamHealth()
        text="\\n".join(f"def func_{i}(value): return value + {i} # example" for i in range(100))
        self.assertIsNone(h.feed(text))
        self.assertIsNone(StreamHealth().feed("English Russian Русский 中文 한국어 العربية Français " * 3))
    def test_mixed_noise(self):
        h=StreamHealth()
        # Vary the numeric part to avoid exact periodic suffixes.
        result=h.feed(" ".join(f"foo{i}漢Жαع한12@/#" for i in range(250)))
        self.assertEqual(result,"sustained_mixed_script_noise")

class ReportTests(unittest.TestCase):
    def test_rare_metrics_not_starved(self):
        with tempfile.TemporaryDirectory() as d:
            m=ResourceMonitor(Path(d))
            ident=("Nano","strata","cfg")
            m.process(("loaded",ident))
            for i in range(80):
                for j in range(6):
                    m.process(("report",ident,"inference.elapsed_s",10,"ok",str(i)))
            for metric in ("model.load_s","tool.parallel_reads.wall_s","web.pack_s"):
                m.process(("report",ident,metric,3,"ok","all"))
            r=m.status()
            self.assertEqual(len(r["measurements"]),REPORT_SERIES)
            self.assertIn("model.load_s|ok|all",r["measurements"])
            self.assertIn("tool.parallel_reads.wall_s|ok|all",r["measurements"])
            self.assertGreater(r["coverage"]["omitted_by_family"]["inference."],0)
            self.assertNotIn("model.load_s",r["coverage"]["unavailable_priority_metrics"])
            self.assertIn("inference.decode_tps",r["coverage"]["unavailable_priority_metrics"])

if __name__=="__main__":
    unittest.main()
