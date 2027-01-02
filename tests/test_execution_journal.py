import json
import sys
import subprocess
import hashlib
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl
from adaptive_routing.execution_journal import (
    ExecutionJournal, TurnMessages, PresentationRound, compact_result, final_text, scope,
)
from swarm.agent_protocol import with_deliverables, FILE_CHECK_SCRIPT

def call(ident, command="touch result", name="sandbox_exec", stage="write"):
    return {"id": ident, "function": {"name": name, "arguments": json.dumps(
        {"command": command, "stage_id": stage, "summary": "Write result"})}}

def result(ident, code=0, stdout="ok"):
    return {"role": "tool", "tool_call_id": ident,
            "content": json.dumps({"exit_code": code, "stdout": stdout, "stderr": ""})}

def start(path):
    c = AgentControl("Implement and deliver files", journal=path, context_id="chat")
    c.control("begin_task", {"objective":"Implement and deliver files", "success_criteria":["result"],
              "steps":[{"id":"write","title":"Writing result","phase":"implement","priority":0},
                       {"id":"deliver","title":"Deliver","phase":"finalize","priority":3}]})
    return c

class JournalTests(unittest.TestCase):
    def test_intent_receipt_checkpoint_and_raw_compaction(self):
        with tempfile.TemporaryDirectory() as d:
            c = start(Path(d)/("a"*32+".json"))
            events = []
            j = ExecutionJournal(c, events.append)
            m = TurnMessages([], j)
            req = call("one")
            j.begin([req])
            c.charge_stage_calls([req], {"sandbox_exec"})
            raw = result("one", stdout="x"*5000)
            self.assertEqual(json.loads(j.path.read_text().splitlines()[0])["event"], "intent")
            # Executor receipt is durable before the main loop even receives the batch.
            j.executor_receipt(raw)
            self.assertEqual(len(j.path.read_text().splitlines()), 2)
            m.append({"role":"assistant","tool_calls":[req]})
            m.append(raw)
            self.assertTrue(json.loads(m[-1]["content"])["output_compacted"])
            self.assertEqual(j.inspect("one", 0, 24000)["output"], raw["content"])
            self.assertIn("one", json.loads(c.journal.read_text())["outcomes"])
            self.assertEqual(len(j.path.read_text().splitlines()), 2)
            self.assertEqual([e["status"] for e in events], ["requested","succeeded"])
            self.assertEqual(scope(c)["stage_title"], "Writing result")
            self.assertEqual(len(m.drain_observations()), 1)
            self.assertEqual(m.drain_observations(), [])

    def test_failed_and_inspection_and_unknown_results_retained(self):
        raw = result("a", stdout="a"*5000)["content"]
        for cmd in ("cat foo", "unknown_program", "ls"):
            self.assertEqual(compact_result(raw,"a","sandbox_exec",{"command":cmd}), raw)
        failed = result("a", 1, "a"*5000)["content"]
        self.assertEqual(compact_result(failed,"a","sandbox_exec",{"command":"touch foo"}), failed)

    def test_resume_does_not_replay_uncertain_action_and_preserves_archive(self):
        with tempfile.TemporaryDirectory() as d:
            old = start(Path(d)/("a"*32+".json"))
            j = ExecutionJournal(old, lambda e: None)
            j.begin([call("known"), call("uncertain","touch another")])
            j.executor_receipt(result("known"))
            new = start(Path(d)/("b"*32+".json"))
            resumed = ExecutionJournal(new, lambda e: None)
            notice = resumed.resume_notice(old.id, {"known"})
            self.assertIn("uncertain", notice)
            self.assertEqual(resumed.inspect("known")["output"], result("known")["content"])
            with self.assertRaises(ValueError):
                resumed.begin([call("again","touch another")])
            third = ExecutionJournal(start(Path(d)/("c"*32+".json")), lambda e: None)
            self.assertIn("uncertain", third.resume_notice(new.id, set()))
            with self.assertRaises(ValueError):
                third.begin([call("again","touch another")])

    def test_private_results_not_archived(self):
        with tempfile.TemporaryDirectory() as d:
            j = ExecutionJournal(start(Path(d)/("a"*32+".json")), lambda e: None)
            j.begin([call("web", name="web_call")])
            j.executor_receipt(result("web",stdout="secret search result"))
            self.assertNotIn("secret search result",j.path.read_text())
            self.assertNotIn("output",j.inspect("web"))

class PresentationTests(unittest.TestCase):
    def test_split_markers_and_plain_fallback(self):
        r = PresentationRound(True)
        events = [r.feed(t) for t in ("<an","swer>","Hello world!","</ans","wer>")]
        self.assertEqual("".join(e.get("answer_preview","") for e in events if e), "Hello world!")
        self.assertEqual(final_text("<answer>Hello world!</answer>"), "Hello world!")
        self.assertEqual(final_text("plain answer"), "plain answer")
        self.assertEqual(final_text("literal <answer> tag"), "literal <answer> tag")
        r = PresentationRound(True)
        events = [r.feed(t) for t in ("Work in progress.\n<an", "swer>Done.", "</answer>")]
        self.assertEqual("".join(e.get("work_text","") for e in events if e), "Work in progress.\n")
        self.assertTrue(any(e.get("answer_started") for e in events if e))
        self.assertEqual(final_text("Work in progress.\n<answer>Done.</answer>"), "Done.")
    def test_active_task_marker_never_previews(self):
        self.assertEqual(PresentationRound(False).feed("<answer>not complete"), {"work_text":"<answer>not complete"})

class ArtifactTests(unittest.TestCase):
    def test_deliverables_use_regular_existing_file_checks(self):
        checks = with_deliverables([{"type":"file","path":"result.patch","min_bytes":12}], ["/workspace/result.patch","report.md"])
        self.assertEqual(len(checks),2)
        self.assertEqual(checks[0]["min_bytes"],12)
        self.assertEqual(checks[1]["path"],"report.md")
        with self.assertRaises(ValueError): with_deliverables([], ["../escape"])
        with self.assertRaises(ValueError): with_deliverables([], [str(i) for i in range(9)])

    def test_artifact_fingerprint_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "out").write_bytes(b"patch content")
            (root / "link").symlink_to(root / "out")
            script = FILE_CHECK_SCRIPT.replace("'/workspace'", repr(d))
            def check(path):
                return subprocess.run([sys.executable, "-I", "-c", script,
                    json.dumps({"path":path,"min_bytes":1,"hash_bytes":1024})],
                    capture_output=True, text=True)
            ok = check("out")
            self.assertEqual(ok.returncode, 0)
            self.assertEqual(json.loads(ok.stdout)["sha256"], hashlib.sha256(b"patch content").hexdigest())
            self.assertNotEqual(check("link").returncode, 0)
            self.assertNotEqual(check("missing").returncode, 0)

if __name__ == "__main__":
    unittest.main()
