import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assistant/src'))
from adaptive_routing.dag_plan import build_dag, DAGPlan, DAG_GLOBAL_TOOL_BUDGET


def node(ident, stage='implementation', flags=None, predecessors=None, successors=None, **kw):
    value = {'id': ident, 'stage': stage, 'task': 'Work on ' + ident,
             'flags': flags or (['backend_implementation'] if stage == 'implementation' else ['testing']),
             'predecessors': predecessors or [], 'successors': successors or []}
    value.update(kw)
    return value


class DAGTests(unittest.TestCase):
    def test_valid_graph_and_budgets(self):
        plan = build_dag([
            node('backend', successors=['test'], complexity='high', importance='high'),
            node('frontend', flags=['frontend_implementation'], successors=['test'], complexity='low', importance='low'),
            node('test', 'execution_testing', ['testing'], ['backend', 'frontend'], ['deliver']),
            node('deliver', 'delivery', ['delivery'], ['test']),
        ])
        self.assertEqual([n.id for n in plan.ready()], ['backend', 'frontend'])
        self.assertLessEqual(sum(n.tool_budget for n in plan.nodes), 63)
        plan.start('backend')
        plan.charge('backend', 2)
        self.assertEqual(plan.remaining('backend'), plan.node('backend').tool_budget - 2)
        self.assertEqual(plan.remaining(), DAG_GLOBAL_TOOL_BUDGET - 2)
        plan.finish('backend')
        self.assertNotIn('backend', [n.id for n in plan.ready()])

    def test_rejects_cycles_duplicates_and_stage_overflow(self):
        with self.assertRaises(ValueError):
            build_dag([node('a', predecessors=['b']), node('b', predecessors=['a'])])
        with self.assertRaises(ValueError):
            build_dag([node('a'), node('a')])
        with self.assertRaises(ValueError):
            build_dag([node(str(i)) for i in range(4)])

    def test_global_budget_cannot_be_overdrawn(self):
        plan = build_dag([node(str(i), complexity='high', importance='high') for i in range(3)],
                         global_tool_budget=3)
        self.assertEqual(sum(n.tool_budget for n in plan.nodes), 3)
        for ident in ('0', '1', '2'):
            plan.start(ident)
            plan.charge(ident)
        with self.assertRaises(ValueError):
            plan.charge('0')

    def test_round_trip_and_retry(self):
        plan = build_dag([node('a', successors=['b']), node('b', 'delivery', ['delivery'], ['a'])])
        restored = DAGPlan.from_dict(plan.to_dict())
        self.assertEqual(restored.to_dict()['nodes'][0]['id'], 'a')
        restored.start('a')
        restored.finish('a', 'partial')
        restored.retry('a', refactor=True)
        self.assertEqual(restored.node('a').retries, 1)
        self.assertEqual(restored.node('a').status, 'pending')
        self.assertIn('refactor', restored.node('a').flags)

    def test_decompose_rewires_successors(self):
        plan = build_dag([
            node('a', successors=['b']),
            node('b', 'delivery', ['delivery'], ['a']),
        ])
        plan.start('a')
        children = plan.decompose('a', [node('a1'), node('a2')])
        self.assertEqual(len(children), 2)
        self.assertEqual(plan.node('a').status, 'decomposed')
        self.assertEqual(set(plan.node('b').predecessors), {'a1', 'a2'})
        self.assertEqual(plan.node('a1').parent_id, 'a')

    def test_explicit_stages_share_global_budget_and_score_nodes(self):
        from adaptive_routing.dag_plan import DAG_NORMAL_TOOL_BUDGET, node_score
        raw = {
            'stages': [
                {'id': 'implementation', 'title': 'Implement', 'phase': 'implement', 'priority': 0},
                {'id': 'delivery', 'title': 'Deliver', 'phase': 'finalize', 'priority': 3},
            ],
            'nodes': [
                node('high', complexity='high', importance='high'),
                node('low', complexity='low', importance='low', predecessors=['high']),
                node('deliver', 'delivery', ['delivery'], ['low']),
            ],
        }
        raw['nodes'] = [{k: v for k, v in item.items() if k != 'successors'}
                        for item in raw['nodes']]
        plan = build_dag(raw)
        self.assertEqual(plan.global_tool_budget, DAG_GLOBAL_TOOL_BUDGET)
        self.assertEqual(plan.stage_order, ['implementation', 'delivery'])
        self.assertEqual(plan.stage_budgets['implementation'] + plan.stage_budgets['delivery'] <= DAG_NORMAL_TOOL_BUDGET, True)
        self.assertGreater(node_score('low', 'high'), node_score('high', 'low'))
        self.assertGreater(plan.node('high').tool_budget, plan.node('low').tool_budget)

    def test_partial_policy_and_single_decomposition(self):
        from adaptive_routing.dag_plan import DECOMPOSITION_STAGE, partial_result_policy
        self.assertEqual(partial_result_policy('low'), 'advance')
        self.assertEqual(partial_result_policy('medium'), 'recover')
        self.assertEqual(partial_result_policy('high'), 'recover')
        plan = build_dag([node('a'), node('b', 'delivery', ['delivery'], ['a'])])
        plan.start('a')
        plan.finish('a', 'partial')
        children = plan.decompose('a', [node('a1'), node('a2'), node('a3')])
        self.assertTrue(plan.decomposition_used)
        self.assertEqual(len(children), 3)
        self.assertTrue(all(n.stage == DECOMPOSITION_STAGE for n in children))
        self.assertEqual(plan.stage_budgets[DECOMPOSITION_STAGE], 20)
        with self.assertRaisesRegex(ValueError, 'Only one decomposition'):
            plan.decompose('a', [node('a4')])

    def test_retry_uses_checkpoint_and_smaller_allowance(self):
        plan = build_dag([node('a', complexity='high', importance='high')])
        plan.start('a')
        plan.charge('a', 2)
        before = plan.node('a').tool_budget
        plan.finish('a', 'partial')
        plan.retry('a')
        self.assertEqual(plan.node('a').tool_budget, before - 2)
        self.assertEqual(plan.node('a').result['attempt_used'], 0)
        self.assertEqual(plan.used_tools, 2)


if __name__ == '__main__':
    unittest.main()

class DAGTaskIntegrationTests(unittest.TestCase):
    def test_dag_only_initialization_and_resume(self):
        import tempfile
        from adaptive_routing.agent_control import AgentControl
        raw = [node('backend', successors=['test']), node('test', 'execution_testing', ['testing'], ['backend'])]
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / 'task.json'
            control = AgentControl('Build a feature', journal=journal, context_id='chat')
            result = control.control('begin_task', {
                'objective': 'Build a feature', 'success_criteria': ['tests pass'], 'dag': {'nodes': raw}})
            self.assertEqual([stage['phase'] for stage in result['stages']],
                             ['explore', 'implement', 'verify', 'finalize'])
            self.assertEqual(control.dag.routing_points, 20)
            self.assertEqual(control.dag.global_tool_budget, DAG_GLOBAL_TOOL_BUDGET)
            control.dag_action('start', 'backend')
            control.dag_action('charge', 'backend', count=2)
            restored = AgentControl('Build a feature', journal=Path(directory) / 'resumed.json', context_id='chat')
            resumed = restored.control('resume_task', {})
            self.assertEqual(resumed['dag']['used_tools'], 2)
            self.assertEqual(restored.dag.node('backend').status, 'running')

    def test_legacy_stage_plan_remains_valid(self):
        from adaptive_routing.agent_control import AgentControl
        control = AgentControl('Build a feature')
        result = control.control('begin_task', {
            'objective': 'Build a feature', 'success_criteria': ['tests pass'],
            'steps': [
                {'id': 'implement', 'title': 'Implement', 'phase': 'implement', 'priority': 0},
                {'id': 'deliver', 'title': 'Deliver', 'phase': 'finalize', 'priority': 3}]})
        self.assertIsNone(control.dag)
        self.assertEqual(len(result['stages']), 2)


class SequentialDAGRegressionTests(unittest.TestCase):
    def test_runtime_admission_and_join(self):
        import json
        from adaptive_routing.agent_control import AgentControl
        c = AgentControl('Build feature')
        c.control('begin_task', {'objective':'Build feature','success_criteria':['done'], 'dag': {'nodes': [node('a'), node('b'), node('test','execution_testing',['testing'],['a','b'])]}})
        c.enforce_stage_limit()
        self.assertEqual(c.active_dag_node().id, 'a')
        call = {'id':'call1','function':{'name':'sandbox_exec','arguments':json.dumps({'stage_id':'implementation','summary':'implement','command':'echo ok'})}}
        c.charge_stage_calls([call], {'sandbox_exec'})
        self.assertEqual(c.dag.used_tools, 1)
        self.assertEqual(c.active_stage()['calls'], 1)
        c.outcomes['call1'] = {'failed':False,'tool':'sandbox_exec'}
        c.control('marked_current_stage_done', {'stage_id':'implementation','node_id':'a','summary':'done','evidence_ids':['call1']})
        self.assertEqual(c.active_dag_node().id,'b')
        self.assertEqual(c.active_stage()['id'],'implementation')
        c.control('marked_current_stage_done', {'stage_id':'implementation','node_id':'b','summary':'done'})
        c.enforce_stage_limit()
        self.assertEqual(c.active_dag_node().id,'test')

    def test_penalty_and_barrier(self):
        from adaptive_routing.agent_control import AgentControl
        c = AgentControl('Build feature')
        c.routing_penalty = 'skip_explore'
        c.control('begin_task', {'objective':'Build feature','success_criteria':['done'], 'dag': {'nodes':[node('a'),node('delivery','delivery',['delivery'])]}})
        self.assertEqual(len(c.stages),3)
        self.assertEqual([n.id for n in c.dag.ready()],['a'])
        with self.assertRaises(ValueError):
            c.advance_stage('done','premature')
