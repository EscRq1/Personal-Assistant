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
from tools.repo_tool import repo_command
from swarm.agent_runtime import WorkerRuntime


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
        from repo_inspect import encode, PAGE_BYTES
        self.assertGreater(len(encode(page)), 3200)
        self.assertLessEqual(len(encode(page)), PAGE_BYTES)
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

    def test_batch_ranges_and_errors(self):
        args = dict(operation="batch", operations=[
            dict(operation="read", path="a.py", limit=1),
            dict(operation="read", path="absent"),
            dict(operation="read", path="a.py", offset=3, limit=100),
        ])
        self.assertEqual(json.loads(shlex.split(repo_command(args))[3]), args)
        first, missing, last = inspect(args)["results"]
        self.assertEqual(first["rows"], [[1, "import os"]])
        self.assertIn("not found", missing["error"])
        self.assertEqual(last["rows"], [[4, "        self.g()"]])
        Path("link").symlink_to("a.py")
        self.assertIn("error", inspect(dict(operation="batch", operations=[
            dict(operation="read", path="link")]))["results"][0])

    def test_batch_validation(self):
        tree = dict(operation="tree")
        for ops in ([], [tree]*7, [None], [dict(operation="batch", operations=[tree])],
                    [dict(tree, path="../bad")], [dict(tree, include_source=True)],
                    [dict(tree, limit=101)], [dict(operation="callees", query="f", exclude_calls=[1])]):
            with self.assertRaises(ValueError):
                repo_command(dict(operation="batch", operations=ops))
        with self.assertRaisesRegex(ValueError, r"operations\[1\].*1 to 100"):
            repo_command(dict(operation="batch", operations=[tree, dict(tree, limit=False)]))

    def test_shared_output_limit(self):
        from repo_inspect import encode, BATCH_BYTES
        Path("many").write_text(("λ"*200 + "\n")*100)
        args = dict(operation="batch", operations=[dict(operation="read", path="many", limit=100)]*6)
        result = inspect(args)
        self.assertLessEqual(len(encode(result)), BATCH_BYTES)
        for item in result["results"]:
            self.assertGreater(len(item["rows"]), 0)
            self.assertEqual(item["next_offset"], len(item["rows"]))

    @unittest.skipUnless(importlib.util.find_spec("tree_sitter"), "install sandbox parser wheels")
    def test_source_filter_and_reuse(self):
        from unittest.mock import patch
        import repo_inspect
        Path("a.py").write_text("def f():\n    a.append(json.loads(x))\n    project.loads(x)\n")
        calls = dict(operation="callees", path="a.py", query="f", callee_filter="all")
        args = dict(operation="batch", operations=[
            dict(operation="definition", query="f", path="a.py", include_source=True),
            dict(calls, exclude_calls=["append", "json.loads"]), calls])
        repo_command(args)
        parser = Mock(wraps=repo_inspect.parser_for("python"))
        with patch.object(repo_inspect, "parser_for", return_value=parser):
            definition, filtered, full = inspect(args)["results"]
        self.assertEqual(parser.parse.call_count, 1)
        self.assertEqual(definition["rows"][0][-1], dict(source=Path("a.py").read_text().rstrip(), read_offset=None))
        self.assertEqual(filtered["filtered"], 2)
        self.assertEqual(filtered["rows"], [["a.py", 3, "f", "project.loads"]])
        self.assertEqual(len(full["rows"]), 3)

    @unittest.skipUnless(importlib.util.find_spec("tree_sitter"), "install sandbox parser wheels")
    def test_source_resume(self):
        Path("a.py").write_text("def f():\n" + "".join(f"    run({n})\n" for n in range(900)))
        result = inspect(dict(operation="definition", query="f", include_source=True))
        from repo_inspect import encode
        self.assertTrue(11000 < len(encode(result)) <= 12000)
        body = result["rows"][0][-1]
        offset = body["read_offset"]
        self.assertEqual(offset, len(body["source"].splitlines()))
        resumed = inspect(dict(operation="read", path="a.py", offset=offset))
        self.assertEqual(resumed["rows"][0], [offset+1, f"    run({offset-1})"])

    def test_batch_aliases_and_defaults(self):
        base = dict(path="a.py", limit=2, query="f", offset=0)
        ops = [dict(action="read", offset=1), dict(op="read", path="b.py", limit=1)]
        Path("b.py").write_text("second file")
        for key, value in [("operations", ops), ("items", ops), ("queries", json.dumps(ops)),
                           ("requests", ops), ("batch", ops)]:
            payload = json.loads(shlex.split(repo_command({key: value, **base}))[3])
            first, second = inspect(payload)["results"]
            self.assertEqual(first["rows"][0], [2, "class A:"])
            self.assertEqual(len(first["rows"]), 2)
            self.assertEqual(second["rows"], [[1, "second file"]])
        one = dict(operation="batch", path="a.py", operations={"action": "read"})
        self.assertEqual(json.loads(shlex.split(repo_command(one))[3])["operations"],
                         [dict(operation="read", path="a.py")])

    def test_bad_aliases_are_rejected(self):
        for args in (dict(operations=[dict(action="tree", op="read")]),
                     dict(items=[dict(op="tree")], path="../bad"),
                     dict(operations=[dict(action="read", path="/etc")]),
                     dict(operations=[dict(op="batch")]), dict(operation="tree", items=[]),
                     dict(operations="["), dict(operations=[dict(op="read", session="parent")]),
                     dict(operation="callees", query="f", callee_filter="none")):
            with self.assertRaises(ValueError):
                repo_command(args)

    @unittest.skipUnless(importlib.util.find_spec("tree_sitter"), "install sandbox parser wheels")
    def test_focused_callees(self):
        Path("a.py").write_text("def f(self):\n    print(len(a))\n    a.append(x)\n    self.append(x)\n"
                                "    json.loads(x)\n    project.loads(x)\n    worker.run()\n")
        args = dict(operation="callees", query="f", path="a.py")
        focused = inspect(args)
        self.assertEqual(focused["filtered"], 4)
        self.assertEqual([r[-1] for r in focused["rows"]], ["self.append", "project.loads", "worker.run"])
        self.assertEqual(len(inspect(dict(args, callee_filter="all"))["rows"]), 7)
        self.assertEqual(len(inspect(dict(args, exclude_calls=["worker.run"]))["rows"]), 2)
        self.assertEqual(len(inspect(dict(operation="callers", query="print"))["rows"]), 1)
        Path("b.ts").write_text("function f(){console.log(x); this.push(x); items.push(x); run()}")
        ts = inspect(dict(args, path="b.ts"))
        self.assertEqual([r[-1] for r in ts["rows"]], ["this.push", "run"])

    def test_large_batch_transport(self):
        from unittest.mock import patch
        import subprocess
        import sandbox.tools as sandbox_tools
        Path("rows").write_text(("λ" * 150 + "\n") * 120)
        args = dict(operation="batch", operations=[dict(operation="read", path="rows")]*3)
        command = repo_command(args)
        payload = shlex.split(command)[3]
        output = subprocess.check_output(
            [sys.executable, "-I", str(BASE / "images/repo_inspect.py"), payload])
        self.assertTrue(22000 < len(output) <= 24000)
        ctx = Mock(cancel_event=threading.Event())
        with patch.object(sandbox_tools, "get_manager") as manager:
            mgr = manager.return_value
            mgr.config.max_command_bytes = 65536
            mgr.config.model_output_bytes = 24000
            mgr.exec.return_value.to_dict.side_effect = lambda: dict(
                stdout=output.decode(), stderr="x"*14000, stdout_truncated=False, stderr_truncated=False)
            result = sandbox_tools.sandbox_exec({"command": command}, ctx, repo_output=True)
            self.assertFalse(result["stdout_truncated"])
            self.assertEqual(json.loads(result["stdout"]), inspect(args))
            self.assertLessEqual(len(output) + len(result["stderr"].encode()), 24000)
            normal = sandbox_tools.sandbox_exec({"command": command}, ctx)
            self.assertTrue(normal["stdout_truncated"])
            self.assertLessEqual(len(normal["stdout"].encode()), 12000)
            self.assertEqual(sandbox_tools.sandbox_exec(
                {"command": command, "repo_output": True}, ctx)["error"], "invalid_arguments")

    def test_default_rows(self):
        Path("lines").write_text("x\n"*60)
        result = inspect(dict(operation="read", path="lines"))
        self.assertEqual(result["next_offset"], 50)
        self.assertEqual(len(result["rows"]), 50)
