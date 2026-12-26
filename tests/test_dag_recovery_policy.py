import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assistant/src'))
from adaptive_routing.dag_plan import build_dag
from adaptive_routing.agent_control import AgentControl, TASK_TOOLS


def graph(importance):
    return [dict(id='a', stage='implementation', task='build', flags=['backend_implementation'], importance=importance),
            dict(id='b', stage='execution_testing', task='test', flags=['testing'], predecessors=['a'])]


def controller(importance):
    c = AgentControl('Build and test a feature')
    c.control('begin_task', dict(objective='Build and test', success_criteria=['works'], dag={'nodes': graph(importance)}))
    c.enforce_stage_limit()
    return c


class RecoveryTests(unittest.TestCase):
    def test_low_partial_scheduler(self):
        c = controller('low')
        n = c.active_dag_node()
        c.dag.charge(n.id, n.tool_budget)
        c.enforce_stage_limit()
        self.assertEqual(n.status, 'running')
        c.enforce_stage_limit()
        self.assertEqual(n.status, 'partial')
        self.assertEqual(c.active_dag_node().id, 'b')
        self.assertEqual(next(s for s in c.stages if s['id']=='implementation')['status'], 'forced_partial')

    def test_high_requires_decomposition(self):
        c = controller('high')
        n = c.active_dag_node()
        c.dag.charge(n.id, n.tool_budget)
        c.enforce_stage_limit()
        c.enforce_stage_limit()
        self.assertEqual(c.pending_decomposition().id, 'a')
        self.assertEqual(c.dag.ready(allow_partial=True), [])
        self.assertIn('decompose_node', [t['function']['name'] for t in c.task_tools(TASK_TOOLS)])
        c.control('decompose_node', {'node_id':'a', 'children':[{'id':'a1','task':'repair','flags':['backend_implementation'],'importance':'low'}]})
        c.enforce_stage_limit()
        self.assertEqual(c.active_dag_node().id, 'a1')
        self.assertEqual(c.active_dag_node().importance, 'high')

    def test_high_cannot_use_stale_advance_marker(self):
        p = build_dag(graph('high'))
        p.start('a'); p.finish('a', 'partial', {'partial_advanced':True})
        self.assertEqual(p.ready(allow_partial=True), [])

    def test_medium_retry_exhaustion_does_not_advance(self):
        p = build_dag(graph('medium'))
        p.start('a'); p.finish('a', 'partial')
        p.node('a').retries = 2
        self.assertEqual(p.recover_partial('a')['decision'], 'decompose')
        self.assertEqual(p.ready(allow_partial=True), [])

    def test_completion_at_exact_cap(self):
        c = controller('low'); n = c.active_dag_node()
        c.dag.charge(n.id, n.tool_budget)
        c.enforce_stage_limit()
        c.control('marked_current_stage_done', {'stage_id':'implementation','node_id':'a','summary':'done'})
        self.assertEqual(n.status, 'completed')

if __name__ == '__main__': unittest.main()
