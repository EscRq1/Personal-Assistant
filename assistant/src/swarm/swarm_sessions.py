"""Logical conversation leases and router-specific scheduling contracts."""
from contextlib import contextmanager
from dataclasses import replace
import threading
import time

import requests

# Module policy and limits (preserve defaults unless intentionally tuning).
DEFAULT_SLOT_PROBE_TIMEOUT_SECONDS = 10
DRAIN_POLL_SECONDS = 0.05
DRAIN_PROBE_TIMEOUT_SECONDS = 5
MAIN_CONTEXT_HEADROOM_TOKENS = 4096


class Sessions:
    """Explicit slot protocol. Slot zero always belongs to the assistant."""

    def __init__(self, router):
        self.router = router
        self.lock = threading.RLock()
        self.active = {}
        self.capacity = 0
        self.model = None
        self.worker_ctx = None

    def _get(self, path, timeout=DEFAULT_SLOT_PROBE_TIMEOUT_SECONDS, model=None):
        params = {} if path == "/health" else {"model": model or self.model}
        with requests.Session() as http:
            http.trust_env = False
            with http.get(self.router.url + path, params=params, timeout=timeout) as response:
                response.raise_for_status()
                return response.json()

    def slots(self, timeout=DEFAULT_SLOT_PROBE_TIMEOUT_SECONDS, model=None):
        rows = self._get("/slots", timeout, model)
        if isinstance(rows, dict):
            rows = rows.get("slots", rows.get("data"))
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise RuntimeError("Invalid slot status")
        return rows

    def _idle(self, rows, slot=None):
        ids = [row.get("id") for row in rows]
        if (len(ids) != self.capacity or any(type(i) is not int for i in ids)
                or set(ids) != set(range(self.capacity))):
            raise RuntimeError("Engine slot IDs do not match advertised capacity")
        return all(row.get("is_processing") is False for row in rows
                   if slot is None or row["id"] == slot)

    def _discover(self):
        return None

    def open(self, alias, minimum, cancel):
        with self.lock:
            if self.capacity or self.active:
                raise RuntimeError("Swarm already open")
            self.model = self.router.payload({"model": alias})["model"]
            try:
                count = self._get("/props").get("total_slots")
                if type(count) is not int or count < max(2, minimum):
                    raise RuntimeError(f"Assistant exposes {count!r} slots, need {max(2, minimum)}")
                self.capacity = count
                if not self._idle(self.slots()):
                    raise RuntimeError("Shared assistant slots must be idle before delegation")
                self.worker_ctx = self._discover()
                if cancel.is_set():
                    raise InterruptedError("Swarm cancelled")
            except BaseException:
                self.capacity = 0
                self.worker_ctx = self.model = None
                raise

    def workers(self, specs, limit):
        eligible = [s for s in specs if 0 < s.slot < self.capacity][:max(0, limit)]
        if not eligible:
            raise ValueError("No configured workers fit the loaded model")
        if self.worker_ctx:
            return [replace(s, context_size=min(s.context_size, self.worker_ctx)) for s in eligible]
        return eligible

    def status(self):
        with self.lock:
            return {"assistant_slot": 0, "engine_slots": self.capacity,
                    "leased_workers": sorted(self.active)}

    def _admit(self, count):
        pass

    @contextmanager
    def reserve(self, slot, cancel):
        """Hold one lease across snapshots, tools and all generations of a task."""
        token = object()
        with self.lock:
            if not 0 < slot < self.capacity or slot in self.active:
                raise ValueError("Invalid or busy worker slot")
            if cancel.is_set():
                raise InterruptedError("Swarm cancelled")
            self._admit(len(self.active) + 1)
            if cancel.is_set():
                raise InterruptedError("Swarm cancelled")
            self.active[slot] = token

        def release(*_):
            with self.lock:
                if self.active.get(slot) is token:
                    del self.active[slot]

        transferred = False

        def submit(pool, fn, *args):
            nonlocal transferred
            if transferred:
                raise RuntimeError("Lease already submitted")

            def run():
                try:
                    return fn(*args)
                finally:
                    release()
            future = pool.submit(run)
            transferred = True
            future.add_done_callback(release)  # includes cancellation before startup
            return future

        try:
            yield submit
        finally:
            # A submitted task owns its reservation until its future completes.
            if not transferred:
                release()

    def _metadata(self, slot):
        return {"id_slot": slot}

    def request(self, body, slot=0):
        with self.lock:
            if slot and slot not in self.active:
                raise RuntimeError("Worker request outside a lease")
            data = self.router.payload(body)
            if self.capacity and data["model"] != self.model:
                raise RuntimeError("Swarm model changed")
            return dict(data, **self._metadata(slot))

    def wait_idle(self, timeout, cancel=None, slot=None):
        deadline = time.monotonic() + timeout
        while cancel is None or not cancel.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Shared inference slots did not drain")
            if self._idle(self.slots(min(DRAIN_PROBE_TIMEOUT_SECONDS, remaining)), slot):
                return
            time.sleep(min(DRAIN_POLL_SECONDS, remaining))
        raise InterruptedError("Slot drain cancelled")

    def close(self, timeout):
        with self.lock:
            if self.active:
                raise RuntimeError("Worker leases still active during shutdown")
            try:
                self.wait_idle(timeout)
            finally:
                # ResourceManager blocks acquisition after a failed drain until restart.
                self.capacity = 0
                self.model = self.worker_ctx = None


class ScheduledSessions(Sessions):
    """The engine chooses physical slots, so verify the entire pool on abort."""

    def _metadata(self, slot):
        return {}

    def _idle(self, rows, slot=None):
        return len(rows) == self.capacity and all(r.get("is_processing") is False for r in rows)


class StrataSessions(ScheduledSessions):
    def _discover(self):
        size = self._get("/health").get("nano_worker_ctx")
        if size is None or size == 0:
            return None
        if type(size) is not int or size < 1:
            raise RuntimeError("Invalid worker context capacity")
        return size

    def _admit(self, count):
        if self.worker_ctx:
            health = self._get("/health")
            total, used = health.get("max_context"), health.get("nano_main_used")
            if (health.get("nano_worker_ctx") != self.worker_ctx or
                    type(total) is not int or type(used) is not int or used < 0):
                raise RuntimeError("Shared context pool unavailable or changed")
            if total - count * self.worker_ctx < used + MAIN_CONTEXT_HEADROOM_TOKENS:
                raise ValueError("Worker would crowd out assistant history. Finish other tasks first.")

    def _metadata(self, slot):
        if not self.worker_ctx:
            return {}
        return {"nano_worker": True} if slot else {"nano_reserved": len(self.active)}
