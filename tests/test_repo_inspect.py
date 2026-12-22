"""Run with the parser wheels pinned in sandbox.Dockerfile."""
import importlib.util
import json
import os
import shlex
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

BASE = Path(__file__).resolve().parents[1] / "assistant"
sys.path[:0] = [str(BASE / "images"), str(BASE / "src")]
from repo_inspect import inspect
from repo_tool import repo_command
from agent_runtime import WorkerRuntime


class Navigation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        Path("a.py").write_text("import os\nclass A:\n    def f(self):\n        self.g()\n")

    @unittest.skipUnless(importlib.util.find_spec("tree_sitter"), "install sandbox parser wheels")
    def test_navigation(self):
        self.assertEqual(inspect(dict(operation="imports"))["rows"], [["a.py", 1, "import os"]])
        self.assertEqual(inspect(dict(operation="definition", query="f"))["rows"], [["a.py", 3, 4, "A.f"]])
        self.assertEqual(inspect(dict(operation="references", query="g"))["rows"][0][1], 4)
        for op, q in [("callers", "g"), ("callees", "f")]:
            self.assertEqual(inspect(dict(operation=op, query=q))["rows"], [["a.py", 4, "A.f", "self.g"]])

    @unittest.skipUnless(importlib.util.find_spec("tree_sitter"), "install sandbox parser wheels")
    def test_languages(self):
        for ext, body in [("ts", "function f(){g()}"), ("tsx", "function f(){g()}"),
                          ("js", "const f = () => g()"), ("c", "void f(){g();}"),
                          ("cpp", "void A::f(){g();}")]:
            path = Path("example." + ext)
            path.write_text(body)
            self.assertEqual(inspect(dict(operation="outline", path=str(path)))["rows"][0][-1], "f")
            self.assertEqual(inspect(dict(operation="callers", path=str(path), query="g"))["rows"][0][2], "f")

    def test_boundaries(self):
        Path("link").symlink_to("a.py")
        self.assertIn("error", inspect(dict(operation="read", path="link")))
        self.assertEqual(inspect(dict(operation="tree"))["rows"], [["a.py"]])
        for bad in (dict(path="../a"), dict(path="/etc"), dict(session="parent"), dict(limit=True)):
            with self.assertRaises(ValueError):
                repo_command(dict(operation="tree", **bad))
        args = dict(operation="search", query="'$(echo x)'")
        self.assertEqual(json.loads(shlex.split(repo_command(args))[3]), args)

    def test_pagination(self):
        Path("b").write_text(("a"*500+"xyz\n")*100)
        page = inspect(dict(operation="search", query="xyz"))
        self.assertLess(len(json.dumps(page)), 3300)
        self.assertIn("xyz", page["rows"][0][2])
        nxt = inspect(dict(operation="read", path="b", offset=page["next_offset"]))
        self.assertEqual(nxt["rows"][0][0], len(page["rows"])+1)

    def test_worker(self):
        manager, session, cancel = Mock(), object(), threading.Event()
        manager.exec.return_value.to_dict.return_value = {"stdout":"ok"}
        call = {"function":{"name":"repo_inspect","arguments":'{"operation":"tree"}'}}
        self.assertEqual(WorkerRuntime._tool(manager,session,call,cancel)["error"], "tool_not_allowed")
        manager.exec.assert_not_called()

    def test_compact_reads(self):
        result = inspect(dict(operation="read", path="a.py", offset=2, limit=1))
        self.assertEqual(result["rows"], [[3, "    def f(self):"]])
        self.assertEqual(result["next_offset"], 3)
        self.assertEqual(result["path"], "a.py")
        Path("node_modules").mkdir()
        Path("node_modules/noise.py").write_text("self.g()")
        Path("binary").write_bytes(b"x\0self.g()")
        self.assertEqual(len(inspect(dict(operation="search",query="self.g"))["rows"]), 1)
