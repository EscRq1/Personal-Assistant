"""Validated, atomic, backend-owned Run settings shared across launches."""
import json
import logging
import os
import tempfile
from pathlib import Path
from threading import RLock

# Module policy and limits (preserve defaults unless intentionally tuning).
MAX_SETTING_STRING_CHARS = 512

DEFAULTS = {
    "model": "",
    "thinking_mode": "low",
    "tool_budget": 8,
    "adaptive_routing": True,
    "web_access": False,
    "memory_access": False,
    "desktop_access": False,
    "extended_rag": True,
    "defer_observer": False,
}


def valid(key, value):
    if key not in DEFAULTS:
        return False
    if type(DEFAULTS[key]) is bool:
        return type(value) is bool
    if key == "model":
        return isinstance(value, str) and len(value) <= MAX_SETTING_STRING_CHARS
    if key == "thinking_mode":
        return isinstance(value, str) and value in {"auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"}
    return type(value) is int and 0 <= value <= 9007199254740991


class RunSettings:
    def __init__(self, path=None):
        self.lock = RLock()
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        self.path = Path(path) if path is not None else root / "personal-assistant" / "run-settings.json"
        self.values = dict(DEFAULTS)
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                raise ValueError("Expected a settings object")
            self.values.update({key: value for key, value in saved.items() if valid(key, value)})
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            logging.exception("Could not read Run settings; using defaults")

    def snapshot(self):
        with self.lock:
            return dict(self.values)

    def update(self, changes):
        if isinstance(changes, dict):
            changes = {key: value for key, value in changes.items() if key != "thinking_budget"}
        if not isinstance(changes, dict) or any(not valid(key, value) for key, value in changes.items()):
            raise ValueError("Invalid run settings")
        with self.lock:
            updated = dict(self.values, **changes)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix=".run-settings-", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(updated, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, self.path)
            finally:
                if os.path.exists(temp):
                    os.unlink(temp)
            self.values = updated
            return dict(updated)


settings = RunSettings()
