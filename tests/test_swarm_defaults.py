"""CPU-only regressions for slot configuration and stage presentation."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from swarm.agent_config import AgentConfig
from swarm.agent_runtime import ProgressReporter


class SwarmTests(unittest.TestCase):
    def test_default_pool(self):
        with patch.dict(os.environ, ASSISTANT_AGENT_CONFIG=str(
                Path(__file__).resolve().parents[1] / "assistant/src/swarm/agents.json")):
            config = AgentConfig.load()
        self.assertEqual(config.max_agents, 8)
        self.assertEqual(config.shared_model.slots, 9)
        self.assertEqual([worker.slot for worker in config.workers], list(range(1, 9)))
        self.assertEqual(config.orchestrator.slot, 0)
        self.assertEqual(config.orchestrator.max_tasks, 24)

    def test_progress_attachment_vs_idle(self):
        ctx = SimpleNamespace()
        progress = ProgressReporter(ctx, "batch")
        progress.set("orchestrator", "attaching worker slots", 2, 8)
        self.assertIn("attaching worker slots 2/8", ctx.backend_stage["summary"])
        progress.set("orchestrator", "orchestrating", 0, 24)
        progress.set("agent1", "queued", 0, 16)
        self.assertIn("orchestrating", ctx.backend_stage["summary"])
        self.assertNotIn("attaching worker slots", ctx.backend_stage["summary"])
        self.assertNotIn("0/24", ctx.backend_stage["summary"])
        self.assertIn("queued 0/16", ctx.backend_stage["summary"])


if __name__ == "__main__":
    unittest.main()
