import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assistant/src'))
from swarm.fork_context import parent_snapshot, inherit_messages, capabilities, MAX_SNAPSHOT_CHARS


class ForkContextTests(unittest.TestCase):
    def test_snapshot_is_bounded_and_copied(self):
        parent = [{'role':'user','content':'hello'}, {'role':'assistant','content':'world'}]
        snap = parent_snapshot(parent, {'fact':'remember'})
        parent[0]['content'] = 'changed'
        self.assertEqual(snap['messages'][0]['content'], 'hello')
        self.assertEqual(snap['memory'], {'fact':'remember'})
        self.assertFalse(snap['native_cross_slot_sharing'])
        self.assertTrue(capabilities().message_snapshot_sharing)

    def test_inherit_preserves_roles_and_memory(self):
        snap = parent_snapshot([{'role':'user','content':'hello'}], {'fact':'remember'})
        messages = inherit_messages(snap)
        self.assertEqual(messages[0]['content'], 'hello')
        self.assertIn('Parent memory snapshot', messages[-1]['content'])

    def test_large_history_is_bounded(self):
        snap = parent_snapshot([{'role':'user','content':'x'*20000} for _ in range(128)])
        import json
        self.assertLessEqual(len(json.dumps(snap['messages'])), MAX_SNAPSHOT_CHARS + 100)


if __name__ == '__main__':
    unittest.main()
