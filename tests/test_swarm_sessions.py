import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from swarm.agent_config import WorkerSpec
from swarm.swarm_sessions import Sessions, ScheduledSessions, StrataSessions


class SessionTests(unittest.TestCase):
    def setup_pool(self, kind=StrataSessions, count=9, dynamic=True):
        self.cancel = threading.Event()
        self.body = {"model": "another-alias"}
        self.health = (dict(nano_worker_ctx=65536, max_context=1048576, nano_main_used=200)
                       if dynamic else {})
        self.rows = [dict(id=i, is_processing=False) for i in range(count)]
        routes = {"/props": {"total_slots": count}, "/slots": self.rows}
        if kind is StrataSessions:
            routes["/health"] = self.health
        sessions = kind(SimpleNamespace(payload=lambda b: dict(b, model="resolved")))
        sessions._get = lambda path, *args: routes[path]
        sessions.open("another-alias", 2, self.cancel)
        return sessions

    def test_mapping(self):
        for kind in (Sessions, ScheduledSessions, StrataSessions):
            s = self.setup_pool(kind, 4, False)
            self.assertEqual([w.slot for w in s.workers([WorkerSpec(i) for i in range(1, 9)], 8)], [1,2,3])
            with s.reserve(2, self.cancel):
                for slot in (0, 2):
                    expected = {"model": "resolved"}
                    if kind is Sessions:
                        expected["id_slot"] = slot
                    self.assertEqual(s.request(self.body, slot), expected)
            s.close(1)

    def test_single_slot(self):
        with self.assertRaises(RuntimeError):
            self.setup_pool(count=1)

    def test_worker_first_and_out_of_order(self):
        s = self.setup_pool()
        with ExitStack() as stack:
            leases = []
            for i in range(1, 9):
                lease = stack.enter_context(ExitStack())
                lease.enter_context(s.reserve(i, self.cancel))
                leases.append(lease)
                self.assertTrue(s.request(self.body, i)["nano_worker"])
                self.assertEqual(s.request(self.body)["nano_reserved"], i)
            for i in (3, 1, 6, 7):
                leases[i].close()
            self.assertEqual(s.status()["leased_workers"], [1,3,5,6])
            self.assertEqual(s.request(self.body)["nano_reserved"], 4)
        self.assertEqual(s.request(self.body)["nano_reserved"], 0)
        s.close(1)
        self.assertNotIn("nano_reserved", s.request(self.body))

    def test_main_protection_and_duplicate(self):
        s = self.setup_pool()
        self.health["nano_main_used"] = 1048576 - 65536 - 4096
        with s.reserve(1, self.cancel):
            for i in (0, 1, 2, 9):
                with self.assertRaises(ValueError), s.reserve(i, self.cancel):
                    self.fail()
        with self.assertRaises(RuntimeError):
            s.request(self.body, 1)
        self.cancel.set()
        with self.assertRaises(InterruptedError), s.reserve(1, self.cancel):
            self.fail()
        s.close(1)

    def test_future_cleanup(self):
        s = self.setup_pool()
        gate = threading.Event()
        with ThreadPoolExecutor(1) as pool:
            with s.reserve(1, self.cancel) as submit:
                first = submit(pool, gate.wait, 4)
            with s.reserve(2, self.cancel) as submit:
                queued = submit(pool, int, "42")
            self.assertTrue(queued.cancel())
            self.assertEqual(s.status()["leased_workers"], [1])
            gate.set()
            self.assertTrue(first.result())
            with s.reserve(1, self.cancel) as submit:
                failed = submit(pool, int, "invalid")
            with self.assertRaises(ValueError):
                failed.result()
        with self.assertRaises(RuntimeError), s.reserve(1, self.cancel) as submit:
            submit(pool, int, "2")
        s.close(1)

    def test_drain_and_recovery(self):
        for kind in (Sessions, ScheduledSessions):
            s = self.setup_pool(kind)
            self.rows[2]["is_processing"] = True
            self.assertEqual(s._idle(self.rows, 1), kind is Sessions)
            with self.assertRaises(TimeoutError):
                s.close(0.001)
            self.rows[2]["is_processing"] = False
            s.open("another-alias", 2, self.cancel)
            s.close(1)
