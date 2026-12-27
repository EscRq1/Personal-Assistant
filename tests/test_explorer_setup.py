"""Offline launcher persistence and CPU explorer configuration contracts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assistant/src"))
from resources.explorer_service import server_command, server_environment
from swarm.agent_config import ExplorerConfig


class ExplorerSetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("ASSISTANT_")}
        self.env.update(XDG_CONFIG_HOME=str(self.root / "xdg"), PYTHON=sys.executable)
        self.engine = self.root / "llama"
        self.server = self.engine / "build/bin/llama-server"
        self.server.parent.mkdir(parents=True)
        self.server.write_text("#!/bin/sh\nexit 0\n")
        self.server.chmod(0o700)
        self.model = self.root / "LFM3 with spaces.gguf"
        self.model.touch()
        self.draft = self.root / "draft.gguf"
        self.draft.touch()
        self.ini = self.root / "models.ini"
        self.ini.write_text("[assistant]\n[observer]\n")
        self.saved = self.root / "xdg/personal-assistant/launcher.conf"

    def run_script(self, script, *args, env=None):
        return subprocess.run(["bash", str(ROOT / script), *map(str, args)], cwd=self.root,
                              env=env or self.env, capture_output=True, text=True)

    def test_setup_persistence_and_precedence(self):
        result = self.run_script("setup.sh", "--configure-only", "--explorer-server", self.server,
                                 "--explorer-model", self.model, "--explorer-threads", 11,
                                 "--explorer-max-tool-calls", 6, "--explorer-request-timeout", 180,
                                 "--explorer-slots", 2, "--explorer-context-size", 65536, "--explorer-enable-thinking", "true", "--explorer-max-report-attempts", 2,
                                 "--explorer-max-retrieval-tokens", 768, "--explorer-max-report-tokens", 3072)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ASSISTANT_EXPLORER_MODEL=" + str(self.model), self.saved.read_text())
        self.assertFalse((self.root / "xdg/personal-assistant/llama.paths").exists())
        result = self.run_script("setup.sh", "--configure-only", "--explorer-threads-batch", 16)
        self.assertEqual(result.returncode, 0, result.stderr)
        flags = ("--llama", "--dir", self.engine, "--config", self.ini, "--check")
        result = self.run_script("start.sh", *flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        def resolved(result):
            return json.loads(next(l.removeprefix("[explorers] ") for l in result.stdout.splitlines()
                                   if l.startswith("[explorers] ")))
        self.assertEqual(resolved(result)["threads"], 11)
        self.assertEqual(resolved(result)["threads_batch"], 16)
        self.assertEqual(resolved(result)["max_tool_calls"], 6)
        self.assertEqual(resolved(result)["slots"], 2)
        self.assertEqual(resolved(result)["context_size"], 65536)
        self.assertIs(resolved(result)["enable_thinking"], True)
        self.assertIs(resolved(self.run_script("start.sh", *flags, "--explorer-enable-thinking", "false"))["enable_thinking"], False)
        self.assertEqual(resolved(result)["max_report_attempts"], 2)
        self.assertEqual(resolved(result)["max_retrieval_tokens"], 768)
        self.assertEqual(resolved(result)["max_report_tokens"], 3072)
        env = dict(self.env, ASSISTANT_EXPLORER_THREADS="13")
        self.assertEqual(resolved(self.run_script("start.sh", *flags, env=env))["threads"], 13)
        self.assertEqual(resolved(self.run_script("start.sh", *flags, "--explorer-threads", 5,
                                                env=env))["threads"], 5)
        self.assertIn("ASSISTANT_EXPLORER_THREADS=11", self.saved.read_text())

    def test_validation_is_atomic_and_disable_can_recover(self):
        result = self.run_script("setup.sh", "--configure-only", "--explorer-server", self.server,
                                 "--explorer-model", self.model)
        self.assertEqual(result.returncode, 0, result.stderr)
        original = self.saved.read_bytes()
        for args in (("--explorer-enable-thinking", "invalid"), ("--explorer-slots", 4), ("--explorer-slots", 5),
                     ("--explorer-max-report-attempts", 0), ("--explorer-max-report-attempts", 6), ("--explorer-context-size", 8192),
                     ("--explorer-port", 8080), ("--explorer-max-iterations", 1),
                     ("--explorer-model", self.root / "missing.gguf"),
                     ("--explorer-speculation", "dflash2")):
            result = self.run_script("setup.sh", "--configure-only", *args)
            self.assertNotEqual(result.returncode, 0, args)
            self.assertEqual(self.saved.read_bytes(), original)
        self.model.unlink()
        result = self.run_script("setup.sh", "--configure-only", "--explorer-enabled", "false")
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_script("setup.sh", "--configure-only", "--explorer-server", "none",
                                 "--explorer-model", "none", "--explorer-enabled", "true")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_explorer_library_path_is_local_to_child(self):
        directory = str(self.server.parent)
        original = os.pathsep.join(["/opt/strata/lib", directory])
        with patch.dict(os.environ, {"LD_LIBRARY_PATH": original,
                                     "CUDA_VISIBLE_DEVICES": "0,1,2,3"}, clear=True):
            env = server_environment(self.server)
            self.assertEqual(env["LD_LIBRARY_PATH"], os.pathsep.join([directory, "/opt/strata/lib"]))
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(env["HIP_VISIBLE_DEVICES"], "")
            self.assertEqual(os.environ["LD_LIBRARY_PATH"], original)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(server_environment(self.server)["LD_LIBRARY_PATH"], directory)
            self.assertNotIn("LD_LIBRARY_PATH", os.environ)

    def test_optional_dflash2_command(self):
        result = self.run_script("setup.sh", "--configure-only",
                                 "--explorer-server", self.server, "--explorer-model", self.model,
                                 "--explorer-speculation", "dflash2", "--explorer-draft-model", self.draft,
                                 "--explorer-draft-tokens", 7)
        self.assertEqual(result.returncode, 0, result.stderr)
        saved_env = dict(line.split("=", 1) for line in self.saved.read_text().splitlines())
        with patch.dict(os.environ, saved_env, clear=True):
            config = ExplorerConfig.load({})
            command = server_command(config, config.server_binary, config.model_path)
            self.assertEqual(command[command.index("--spec-type") + 1], "draft-dflash2")
            self.assertEqual(command[command.index("--spec-draft-n-max") + 1], "7")
            self.assertEqual(command[command.index("-ngld") + 1], "0")
        result = self.run_script("setup.sh", "--configure-only", "--explorer-speculation", "off")
        self.assertEqual(result.returncode, 0, result.stderr)
        saved_env = dict(line.split("=", 1) for line in self.saved.read_text().splitlines())
        with patch.dict(os.environ, saved_env, clear=True):
            config = ExplorerConfig.load({})
            self.assertNotIn("-md", server_command(config, config.server_binary, config.model_path))


if __name__ == "__main__":
    unittest.main()
