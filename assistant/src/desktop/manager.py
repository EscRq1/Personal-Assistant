"""Own the project's desktop worker, its IPC connection and its lifecycle."""

import atexit
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from desktop.models import ActRequest, Settings
from desktop.protocol import receive_message, send_message
from common.user_approvals import has_desktop_access

DEFAULT_DESKTOP_CONFIG = {"enabled": True, "mode": "current", "width": 1440, "height": 900}

# Module policy and limits (preserve defaults unless intentionally tuning).
MIN_DISPLAY_DIMENSION = 320
MAX_DISPLAY_DIMENSION = 7680
WORKER_START_TIMEOUT_SECONDS = 15
WORKER_EXIT_TIMEOUT_SECONDS = 3
WORKER_LOCK_POLL_SECONDS = 0.05
WORKER_CANCEL_TIMEOUT_SECONDS = 3
WORKER_ACTION_TIMEOUT_SECONDS = 130
WORKER_REPLY_TIMEOUT_SECONDS = 5

log = logging.getLogger(__name__)
SOURCE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = SOURCE_DIR


def interrupted(ctx):
    return ctx.cancel_event.is_set() or bool(getattr(ctx, "pending_updates", None))


def check_targets(action, view):
    """Only accept references from the most recent observation of this turn."""
    steps = action.steps if action.kind == "sequence" else [action]
    refs = {target["ref"] for target in view["targets"]}
    for step in steps:
        ref = getattr(step, "ref", None)
        if ref is not None and ref not in refs:
            raise ValueError("Unknown ref")
    if action.kind == "window" and not any(w["id"] == action.window_id for w in view["windows"]):
        raise ValueError("Unknown window")


class DesktopManager:
    def __init__(self, config_path=None):
        path = Path(config_path) if config_path else PROJECT_DIR / "desktop_config.json"
        self.config = dict(DEFAULT_DESKTOP_CONFIG)
        if path.exists():
            self.config.update(json.loads(path.read_text()))
        if type(self.config["enabled"]) is not bool or self.config["mode"] not in ("current", "virtual"):
            raise ValueError("Invalid desktop_config.json enabled/mode")
        for dimension in ("width", "height"):
            if type(self.config[dimension]) is not int or not MIN_DISPLAY_DIMENSION <= self.config[dimension] <= MAX_DISPLAY_DIMENSION:
                raise ValueError(f"Invalid desktop {dimension}")
        self.settings = Settings.model_validate(self.config.get("navigation", {}))
        self.lock = threading.RLock()
        self.send_lock = threading.Lock()
        self.last_view = None
        self.connection = None
        self.process = None
        self.closing = threading.Event()
        self.display = ""
        self.authority = ""
        self.last_error = ""
        atexit.register(self.close)

    @property
    def enabled(self):
        return self.config["enabled"]

    def _worker_command(self, fd):
        return [
            sys.executable,
            "-m",
            "desktop.runtime",
            "--fd",
            str(fd),
            "--mode",
            self.config["mode"],
            "--width",
            str(self.config["width"]),
            "--height",
            str(self.config["height"]),
            "--navigation",
            self.settings.model_dump_json(),
        ]

    def _send(self, message):
        with self.send_lock:
            send_message(self.connection, message)

    def start(self):
        with self.lock:
            if not self.enabled or self.closing.is_set():
                return False
            if self.process is not None and self.process.poll() is None:
                return True
            self._dispose()
            child = None
            try:
                self.connection, child = socket.socketpair()
                self.connection.settimeout(5)
                self.process = subprocess.Popen(
                    self._worker_command(child.fileno()),
                    cwd=SOURCE_DIR,
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                )
                child.close()
                ready = receive_message(self.connection, timeout=WORKER_START_TIMEOUT_SECONDS)
                if not ready.get("ready"):
                    raise RuntimeError(ready.get("error", "Desktop worker startup failed"))
                self.display = ready.get("display", "")
                self.authority = ready.get("authority", "")
                self.last_error = ""
                log.info(
                    "Desktop worker ready on display %s (%s mode)", self.display, self.config["mode"]
                )
                return True
            except (OSError, EOFError, ValueError, RuntimeError) as error:
                self.last_error = str(error)
                self._dispose()
                log.warning("Desktop unavailable: %s", self.last_error)
                return False
            finally:
                if child is not None:
                    child.close()

    def _dispose(self):
        self.last_view = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        process, self.process = self.process, None
        if process is not None:
            # The worker and its Xvfb/Openbox children share this owned process group.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=WORKER_EXIT_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            # Clean up descendants if the worker exited before them.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.display = ""
        self.authority = ""

    def close(self):
        # Signal active input without waiting for the transaction lock.
        self.closing.set()
        with self.lock:
            self._dispose()

    def call(self, command, ctx, body=None):
        if not self.enabled:
            return {"error": "Desktop control is disabled in desktop_config.json."}
        if ctx is None:
            return {"error": "Desktop tools require an active request context."}
        if command not in ("observe", "act"):
            return {"error": "Desktop command unavailable in this context"}
        if not has_desktop_access(ctx):
            return {"error": "desktop_access_required", "message": "Ask for desktop access first."}
        while not self.lock.acquire(timeout=WORKER_LOCK_POLL_SECONDS):
            if ctx.cancel_event.is_set() or self.closing.is_set():
                return {"error": "Request cancelled."}
        stop_sent = False
        cancel_started = None

        def cancel_if_needed():
            nonlocal stop_sent, cancel_started
            if (
                interrupted(ctx) or self.closing.is_set() or not has_desktop_access(ctx)
            ) and not stop_sent:
                self._send({"command": "stop"})
                stop_sent = True
                cancel_started = time.monotonic()
            if cancel_started is not None and time.monotonic() - cancel_started > WORKER_CANCEL_TIMEOUT_SECONDS:
                raise TimeoutError("Desktop cancellation did not drain")

        try:
            if ctx.cancel_event.is_set() or self.closing.is_set():
                return {"error": "Request cancelled."}
            if not has_desktop_access(ctx):
                return {"error": "desktop_access_required"}
            if not self.start():
                return {"error": self.last_error or "Desktop control is unavailable."}
            if self.closing.is_set() or not has_desktop_access(ctx):
                return {"error": "Request cancelled or desktop access revoked."}
            # Bind frames to one approved turn without retaining its conversation.
            if not hasattr(ctx, "_desktop_session"):
                import secrets

                ctx._desktop_session = secrets.token_hex(16)
            if interrupted(ctx):
                return {"error": "Turn changed. Observe again."}
            if command == "act":
                try:
                    request = ActRequest.model_validate(body)
                    body = request.model_dump(exclude_none=True)
                    if not self.last_view or self.last_view[:2] != (
                        ctx._desktop_session,
                        request.frame_id,
                    ):
                        return {"error": "Frame unavailable for this turn. Observe again."}
                    check_targets(request.action, self.last_view[2])
                except (ValueError, TypeError):
                    return {"error": "Invalid action, window or target. Check the current observation."}
            if interrupted(ctx) or not has_desktop_access(ctx) or self.closing.is_set():
                return {"error": "Desktop action cancelled"}
            self.last_view = None
            self._send({"command": command, "body": body, "session": ctx._desktop_session})
            result = receive_message(self.connection, timeout=WORKER_ACTION_TIMEOUT_SECONDS, on_wait=cancel_if_needed)
            cancel_if_needed()
            if stop_sent:
                # Socket ordering ensures stop is processed before resume. The
                # action response has drained before the next command starts.
                self._send({"command": "resume"})
                receive_message(self.connection, timeout=WORKER_REPLY_TIMEOUT_SECONDS)
                return {"error": "Request cancelled."}
            view = result.get("observation", result)
            if view.get("frame_id"):
                self.last_view = (ctx._desktop_session, view["frame_id"], {
                    "targets": [{"ref": t["ref"]} for t in view.get("targets", [])],
                    "windows": [{"id": w["id"]} for w in view.get("windows", [])],
                })
            return result
        except (OSError, EOFError, ValueError, RuntimeError) as error:
            self.last_error = str(error)
            self._dispose()
            return {
                "error": "Desktop worker failed. Input may have partially executed. Observe again before acting.",
                "detail": self.last_error,
            }
        finally:
            self.lock.release()
