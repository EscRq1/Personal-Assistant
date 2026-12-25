import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assistant/src'))
from adaptive_routing.dag_plan import build_dag
from adaptive_routing.dag_execution import DAGExecution


def plan():
    return build_dag([
        {'id':'a','stage':'implementation','task':'Implement','flags':['backend_implementation'],'successors':['b']},
        {'id':'b','stage':'execution_testing','task':'Test','flags':['testing'],'predecessors':['a']},
    ])


class ExecutionTests(unittest.TestCase):
    def test_completion_advances(self):
        ex = DAGExecution(plan())
        ex.begin('a','worker1')
        ex.charge_tools('a',1)
        out = ex.finish('a', {'status':'completed','used_tools':1})
        self.assertEqual(out['decision'],'advance')
        self.assertEqual([n.id for n in ex.plan.ready()], ['b'])

    def test_partial_does_not_advance_by_default(self):
        ex = DAGExecution(plan())
        ex.begin('a','worker1')
        out = ex.finish('a', {'status':'partial'})
        self.assertEqual(out['decision'],'retry')
        self.assertEqual(ex.plan.node('a').status,'pending')
        self.assertEqual([n.id for n in ex.plan.ready()], ['a'])

    def test_model_decision_requires_policy(self):
        ex = DAGExecution(plan())
        ex.begin('a','worker1')
        with self.assertRaises(ValueError):
            ex.finish('a', {'status':'partial'}, decision='advance')

    def test_concurrency_limit(self):
        p = build_dag([{'id':str(i),'stage':'implementation','task':'x','flags':['backend_implementation']} for i in range(3)])
        ex = DAGExecution(p)
        for i in range(3):
            ex.begin(str(i),f'worker{i}')
        with self.assertRaises(ValueError):
            ex.begin('0','worker4')


if __name__ == '__main__':
    unittest.main()
