"""Own exactly one foreground server and its private Linux session."""
import atexit
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import requests

from swarm.swarm_sessions import Sessions
from resources.reasoning_capabilities import EffortDiscovery, load_overrides

# Module policy and limits (preserve defaults unless intentionally tuning).
HEALTH_PROBE_TIMEOUT_SECONDS = 2
DEFAULT_LAUNCH_TIMEOUT_SECONDS = 180
PROCESS_EXIT_TIMEOUT_SECONDS = 10
STARTUP_POLL_SECONDS = 0.2
GROUP_EXIT_POLL_SECONDS = 0.05


def executable(path):
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"Missing or non-executable server: {path}")
    return path


def _session_members(sid):
    # Both engines can put a worker in another process group in our session.
    # Exclude zombies: only the parent/reaper can collect them.
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            state, _, _, session, *_ = (proc / "stat").read_bytes().rsplit(b") ", 1)[1].split()
            if state != b"Z" and int(session) == sid:
                yield int(proc.name)
        except (OSError, ValueError, IndexError):
            continue


class RouterProcess:
    session_type = Sessions
    native = False
    name = "router"
    host = "127.0.0.1"

    def __init__(self, root, config):
        self.sessions = self.session_type(self)
        self.root = root
        self.models_preset = config
        self.port = int(os.getenv("ASSISTANT_ROUTER_PORT", "8080"))
        if not 1 <= self.port <= 65535:
            raise ValueError("Invalid ASSISTANT_ROUTER_PORT")
        self.url = f"http://{self.host}:{self.port}"
        self.process = self.process_group_id = None
        self.lock = threading.RLock()
        self.http = requests.Session()
        self.http.trust_env = False
        self.effort_discovery = EffortDiscovery(self, load_overrides(config))

    def reasoning_capabilities(self, alias):
        return self.effort_discovery.get(alias)

    def invalidate_reasoning_capabilities(self, alias=None):
        self.effort_discovery.invalidate(alias)

    def environment(self):
        env = os.environ.copy()
        devices = env.get(self.name.upper() + "_CUDA_VISIBLE_DEVICES")
        if devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = devices
        return env

    def payload(self, body):
        return body

    def running(self):
        return self.process is not None and self.process.poll() is None

    def _ready(self):
        return self.http.get(self.url + "/health", timeout=HEALTH_PROBE_TIMEOUT_SECONDS).status_code == 200

    def _launch(self, command, timeout=DEFAULT_LAUNCH_TIMEOUT_SECONDS, cancel=None):
        with self.lock:
            if self.running():
                return
            self.kill()
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.host, self.port))  # Never adopt a pre-existing listener.
            self.process = subprocess.Popen(
                [*command, "--host", self.host, "--port", str(self.port)],
                cwd=self.cwd, env=self.environment(), start_new_session=True)
            self.process_group_id = self.process.pid
            atexit.register(self.terminate)
            print(f"[{self.name}] PID = PGID = {self.process.pid}, {self.url}", flush=True)
            try:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("Startup cancelled")
                    if not self.running():
                        raise RuntimeError(f"{self.name} exited during startup ({self.process.returncode})")
                    try:
                        if self._ready() and self.running():
                            return
                    except (requests.ConnectionError, requests.Timeout):
                        pass
                    time.sleep(STARTUP_POLL_SECONDS)
                raise TimeoutError(f"{self.name} did not become ready within {timeout}s")
            except BaseException:
                self.kill()
                raise

    def _stop(self, grace):
        with self.lock:
            sid = self.process_group_id
            if sid is None:
                return
            if grace:
                try:
                    os.killpg(sid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    pass
            try:
                os.killpg(sid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=PROCESS_EXIT_TIMEOUT_SECONDS)
            if Path("/proc/self/stat").exists():
                deadline = time.monotonic() + 10
                while remaining := list(_session_members(sid)):
                    for pid in remaining:
                        try:
                            if os.getsid(pid) == sid:
                                os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Server session {sid} still active: {remaining}")
                    time.sleep(GROUP_EXIT_POLL_SECONDS)
            self.process = self.process_group_id = None
            atexit.unregister(self.terminate)

    def terminate(self, timeout=PROCESS_EXIT_TIMEOUT_SECONDS):
        self._stop(timeout)

    def kill(self):
        self._stop(0)

    def restart(self):
        with self.lock:
            self.kill()
            self.start()
