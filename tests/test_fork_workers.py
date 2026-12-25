import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assistant/src'))
from adaptive_routing.dag_plan import FORK_CONTEXT_SIZE, build_dag
from swarm.fork_workers import ForkWorkerController


def plan():
    return build_dag([{
        'id': 'backend', 'stage': 'implementation', 'task': 'Implement backend',
        'flags': ['backend_implementation'], 'complexity': 'medium', 'importance': 'medium',
        'tool_budget': 4,
    }])


class Dispatch:
    def __init__(self, capacity=FORK_CONTEXT_SIZE):
        self.requests = []
        self.capacity_value = capacity
        self.sequence = 0
    def context_capacity(self, worker_id):
        return self.capacity_value
    def dispatch_fork(self, request):
        self.sequence += 1
        self.requests.append(request)
        return {'task_id': f'fork{self.sequence}', 'worker_id': request.get('worker_id') or 'worker1'}


class ForkWorkerTests(unittest.TestCase):
    def test_hidden_dispatch_and_parent_context(self):
        dispatch = Dispatch()
        controller = ForkWorkerController(plan(), dispatch)
        result = controller.start('backend', parent_messages=[
            {'role': 'system', 'content': 'hidden system'},
            {'role': 'user', 'content': 'parent request'},
        ], memory={'key': 'value'})
        self.assertTrue(result['hidden'])
        self.assertEqual(result['worker_type'], 'fork')
        request = dispatch.requests[0]
        self.assertTrue(request['hidden'])
        self.assertEqual(request['assignment'].task, 'Implement backend')
        self.assertEqual(request['messages'][-2]['content'], 'parent request')
        self.assertIn('Parent memory snapshot', request['messages'][-1]['content'])
        self.assertFalse(result['context']['native_cross_slot_sharing'])

    def test_capacity_is_not_silently_reduced(self):
        controller = ForkWorkerController(plan(), Dispatch(capacity=65536))
        with self.assertRaisesRegex(ValueError, '131072'):
            controller.start('backend')
        self.assertEqual(controller.plan.node('backend').status, 'pending')

    def test_concurrency_and_reusable_worker(self):
        dispatch = Dispatch()
        controller = ForkWorkerController(plan(), dispatch, max_active=1)
        controller.start('backend')
        with self.assertRaisesRegex(ValueError, 'concurrency'):
            controller.start('backend')
        controller.finish('fork1', {'status': 'completed', 'budget': {'tool_calls_used': 0}})
        self.assertEqual(controller.execution.active, {})

    def test_tool_charge_is_applied_once(self):
        dispatch = Dispatch()
        controller = ForkWorkerController(plan(), dispatch)
        controller.start('backend')
        controller.charge_tools('backend', 2)
        controller.finish('fork1', {
            'status': 'completed', 'tool_charges_recorded': True,
            'budget': {'tool_calls_used': 2}, 'dag_used_tools': 2,
        })
        self.assertEqual(controller.plan.used_tools, 2)
        self.assertEqual(controller.plan.node('backend').result['used_tools'], 2)

    def test_partial_result_does_not_advance_successor(self):
        raw = plan().to_dict()['nodes']
        raw.append({'id': 'test', 'stage': 'execution_testing', 'task': 'Test',
                    'flags': ['testing'], 'predecessors': ['backend']})
        graph = build_dag(raw)
        controller = ForkWorkerController(graph, Dispatch())
        controller.start('backend')
        result = controller.finish('fork1', {'status': 'partial', 'budget': {'tool_calls_used': 0}})
        self.assertEqual(graph.node('backend').status, 'partial')
        self.assertEqual(graph.node('test').status, 'pending')
        self.assertNotIn('test', [n.id for n in graph.ready()])


if __name__ == '__main__':
    unittest.main()
