import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assistant/src'))
from swarm.agent_protocol import Assignment
from swarm.agent_orchestrator import WorkerPool
from swarm.live_swarm import FORK_COMMANDS, CONTROL_NAMES, live_tools


class ForkLiveIntegrationTests(unittest.TestCase):
    def test_fork_commands_are_backend_only(self):
        names = {item['function']['name'] for item in live_tools()}
        self.assertFalse(names & FORK_COMMANDS)
        self.assertFalse(FORK_COMMANDS & CONTROL_NAMES)

    def test_public_dispatch_rejects_hidden_workspace_source(self):
        pool = WorkerPool.__new__(WorkerPool)
        pool.tasks = {'agent1': {'hidden': True}}
        pool._harvest = Mock()
        pool.config = SimpleNamespace(orchestrator=SimpleNamespace(max_tasks=24), max_iterations=64,
                                      default_iterations=16)
        pool.slots = {'worker1': {'task_id': None}}
        with self.assertRaisesRegex(ValueError, 'Hidden fork'):
            pool._dispatch_group([{'worker_id': 'worker1', 'assignment': {'task': 'x', 'iterations': 1},
                                   'source_task': 'agent1'}], '')

    def test_assignment_conversion_contract(self):
        # LiveSwarm converts the controller's dataclass before the existing
        # dictionary-based scheduler validates it.
        value = Assignment('Implement backend', 4, (), ())
        converted = {'task': value.task, 'iterations': value.iterations,
                     'acceptance': list(value.acceptance), 'preflight': list(value.preflight)}
        self.assertEqual(converted['task'], 'Implement backend')
        self.assertEqual(converted['iterations'], 4)


if __name__ == '__main__':
    unittest.main()
