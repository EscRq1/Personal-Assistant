"""Runtime policy independent of any one chat or inference engine."""
from threading import RLock

DEFAULTS = {"extended_rag": True, "defer_observer": False}


class RunSettings:
    def __init__(self):
        self.lock = RLock()
        self.values = dict(DEFAULTS)

    def snapshot(self):
        with self.lock:
            return dict(self.values)

    def update(self, changes):
        if not isinstance(changes, dict) or any(
                key not in DEFAULTS or type(value) is not bool
                for key, value in changes.items()):
            raise ValueError("Invalid run settings")
        with self.lock:
            self.values.update(changes)
            return dict(self.values)


settings = RunSettings()
