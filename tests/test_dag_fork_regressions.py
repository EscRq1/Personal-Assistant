import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assistant/src'))
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS
from swarm.agent_orchestrator import WorkerPool
from adaptive_routing.dag_plan import build_dag
from swarm.fork_workers import ForkWorkerController


DAG = {'nodes': [{
    'id': 'backend', 'stage': 'implementation', 'task': 'Implement backend',
    'flags': ['backend_implementation'], 'tool_budget': 4,
}]}


def steps():
    return [
        {'id': 'edit', 'title': 'Edit', 'phase': 'implement', 'priority': 0},
        {'id': 'deliver', 'title': 'Deliver', 'phase': 'finalize', 'priority': 3},
    ]


class DagForkRegressionTests(unittest.TestCase):
    def test_begin_task_schema_allows_dag_without_steps(self):
        schema = next(t for t in TASK_TOOLS if t['function']['name'] == 'begin_task')
        required = schema['function']['parameters']['required']
        self.assertNotIn('steps', required)
        control = AgentControl('Implement changes')
        control.control('begin_task', {
            'objective': 'Implement changes', 'success_criteria': ['working patch'],
            'dag': DAG,
        })
        self.assertIsNotNone(control.dag)
        self.assertEqual(len(control.stages), 4)

    def test_begin_task_schema_requires_exactly_one_planning_mode(self):
        schema = next(t for t in TASK_TOOLS if t['function']['name'] == 'begin_task')
        parameters = schema['function']['parameters']
        self.assertEqual(parameters['oneOf'], [{'required': ['steps']}, {'required': ['dag']}])
        self.assertNotIn('steps', parameters['required'])
        self.assertNotIn('dag', parameters['required'])
        control = AgentControl('Implement changes')
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            control.control('begin_task', {
                'objective': 'Implement changes', 'success_criteria': ['working patch'],
                'steps': steps(), 'dag': DAG,
            })

    def test_dag_schema_exposes_only_canonical_node_fields(self):
        from adaptive_routing.dag_plan import DAG_SCHEMA
        node_schema = DAG_SCHEMA['properties']['nodes']['items']
        self.assertEqual(node_schema['required'], ['id', 'stage', 'task', 'flags'])
        self.assertEqual(set(node_schema['properties']), {
            'id', 'stage', 'task', 'predecessors', 'flags', 'complexity', 'importance', 'requirements',
        })
        self.assertEqual(DAG_SCHEMA['required'], ['stages', 'nodes'])
        self.assertEqual(DAG_SCHEMA['properties']['nodes']['minItems'], 1)
        self.assertEqual(node_schema['properties']['flags']['minItems'], 1)
        self.assertEqual(node_schema['properties']['stage']['enum'], [
            'exploration', 'implementation', 'execution_testing', 'delivery',
        ])

    def test_begin_task_still_requires_a_planning_representation(self):
        control = AgentControl('Implement changes')
        with self.assertRaisesRegex(ValueError, 'steps or a DAG'):
            control.control('begin_task', {
                'objective': 'Implement changes', 'success_criteria': ['working patch'],
            })

    def test_legacy_steps_remain_supported(self):
        control = AgentControl('Implement changes')
        control.control('begin_task', {
            'objective': 'Implement changes', 'success_criteria': ['working patch'],
            'steps': steps(),
        })
        self.assertIsNone(control.dag)
        self.assertEqual([s['id'] for s in control.stages], ['edit', 'deliver'])

    def test_public_dispatch_cannot_request_hidden_tasks(self):
        pool = WorkerPool.__new__(WorkerPool)
        with self.assertRaisesRegex(ValueError, 'Unknown delegate_worker arguments|Provide a nonempty assignments list'):
            pool._dispatch({'hidden': True, 'assignment': {'task': 'x'}})
        with self.assertRaisesRegex(ValueError, 'Unknown delegate_worker arguments|Provide a nonempty assignments list'):
            pool._dispatch_many({'hidden': True, 'assignments': []})

    def test_instrumented_charge_mismatch_is_rejected(self):
        class Dispatch:
            def dispatch_fork(self, request):
                return {'task_id': 'agent1', 'worker_id': 'worker1'}
            def context_capacity(self, worker_id):
                return 131072

        controller = ForkWorkerController(build_dag(DAG), Dispatch())
        controller.start('backend')
        controller.charge_tools('backend', 1)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            controller.finish('agent1', {
                'status': 'completed', 'tool_charges_recorded': True,
                'budget': {'tool_calls_used': 2},
            })
        self.assertEqual(controller.plan.node('backend').status, 'running')
        self.assertEqual(controller.records['backend'].status, 'running')
        self.assertIn('backend', controller.execution.active)

    def test_uninstrumented_result_charges_only_the_delta(self):
        class Dispatch:
            def dispatch_fork(self, request):
                return {'task_id': 'agent1', 'worker_id': 'worker1'}
            def context_capacity(self, worker_id):
                return 131072

        controller = ForkWorkerController(build_dag(DAG), Dispatch())
        controller.start('backend')
        controller.charge_tools('backend', 1)
        controller.finish('agent1', {
            'status': 'completed', 'tool_charges_recorded': False,
            'budget': {'tool_calls_used': 3},
        })
        self.assertEqual(controller.plan.used_tools, 3)


    def test_retry_allows_a_new_fork_and_preserves_tool_usage(self):
        class Dispatch:
            def __init__(self):
                self.sequence = 0
            def dispatch_fork(self, request):
                self.sequence += 1
                return {'task_id': f'agent{self.sequence}', 'worker_id': 'worker1'}
            def context_capacity(self, worker_id):
                return 131072

        controller = ForkWorkerController(build_dag(DAG), Dispatch())
        controller.start('backend')
        controller.charge_tools('backend', 1)
        controller.finish('agent1', {
            'status': 'partial', 'tool_charges_recorded': True,
            'budget': {'tool_calls_used': 1},
        })
        controller.retry('backend')
        self.assertEqual(controller.plan.node('backend').status, 'pending')
        self.assertEqual(controller.plan.used_tools, 1)
        accepted = controller.start('backend')
        self.assertEqual(accepted['task_id'], 'agent2')
        self.assertEqual(controller.plan.node('backend').status, 'running')



if __name__ == '__main__':
    unittest.main()
