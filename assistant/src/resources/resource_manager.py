import threading
import time
from enum import Enum

import requests
from contextlib import contextmanager
from colorama import Fore
from resources.resource_monitor import resource_monitor, timed

# Module policy and limits (preserve defaults unless intentionally tuning).
DEFAULT_REQUEST_TIMEOUT_SECONDS = 300
MODEL_LIST_TIMEOUT_SECONDS = 10
MODEL_OPERATION_TIMEOUT_SECONDS = 30
MODEL_SWITCH_POLL_SECONDS = 0.5
MODEL_LOAD_POLL_SECONDS = 0.2


class GPUResource(str, Enum):
    NONE = "none"
    ASSISTANT = "assistant"
    OBSERVER = "observer"


class ResourceManager:
    """
    Central owner of GPU-heavy resources.

    Invariant:
        One working model or observer
        owns the GPU group at a time.

    Shared agents use the assistant router model under shared_agent_batch();
    their HTTP requests run concurrently while model switching is excluded.
    CPU background models are managed independently.
    """

    def __init__(
        self,
        router_url: str = "http://127.0.0.1:8080",
        assistant_model: str = "assistant",
        observer_model: str = "observer",
        request_timeout: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    ):
        self.router = None
        self.router_url = router_url.rstrip("/")
        self.assistant_model = assistant_model
        self.observer_model = observer_model
        self.request_timeout = request_timeout

        self.current_owner = GPUResource.NONE

        # One global lock protects:
        #   resource switching
        #   model load/unload
        #
        # Use RLock because some public methods call internal helpers
        # that may themselves touch manager state.
        self.lock = threading.RLock()

        self._agent_cleanup_failed = False
        self._shared_agents_active = False

        print(
            f"{Fore.CYAN}"
            "[RESOURCE MANAGER] initialized"
        )

    # ============================================================
    # State
    # ============================================================

    def owner(self) -> GPUResource:
        return self.current_owner

    # ============================================================
    # Inference router
    # ============================================================

    def _get_models(self) -> list:
        if self.router and self.router.native:
            return self.router.models()
        response = requests.get(
            f"{self.router_url}/models",
            timeout=MODEL_LIST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

        data = response.json()
        models = data.get("data", data)

        if not isinstance(models, list):
            raise RuntimeError(
                "Unexpected /models response from llama.cpp router"
            )

        return models

    def _get_model_info(self, model_name: str):
        for model in self._get_models():
            if model.get("id") == model_name:
                return model

        return None

    def _is_loaded(self, model_name: str) -> bool:
        
        def getStatus():

            info = self._get_model_info(model_name)

            if not info:
                return False
            status = info.get("status")

            if isinstance(status, dict):
                status = status.get("value")

            return status
        status = getStatus()
        if status not in ["loaded","loading"]:
            return False
        elif status == "loading":
            deadline = time.monotonic() + self.request_timeout

            
            while time.monotonic() < deadline:
                status = getStatus()
                if status == "loaded":
                    return True

                if status != "loading":
                    return False

                time.sleep(MODEL_SWITCH_POLL_SECONDS)

            raise TimeoutError(
                f"Timed out waiting for {model_name} to load"
            )

        return True

    def _unload_model(self, model_name: str) -> None:
        if self.router and self.router.native:
            self.router.unload(model_name)
            return
        print(
            f"{Fore.YELLOW}"
            f"[RESOURCE MANAGER] unloading llama model: {model_name}"
        )

        response = requests.post(
            f"{self.router_url}/models/unload",
            json={"model": model_name},
            timeout=MODEL_OPERATION_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

        deadline = time.monotonic() + 30.0

        while time.monotonic() < deadline:
            info = self._get_model_info(model_name)

            if info is None:
                print(
                    f"{Fore.GREEN}"
                    f"[RESOURCE MANAGER] {model_name} fully unloaded"
                )
                return

            status = info.get("status")

            if isinstance(status, dict):
                status = status.get("value")

            if status == "unloaded":
                print(
                    f"{Fore.GREEN}"
                    f"[RESOURCE MANAGER] {model_name} fully unloaded"
                )
                return

            time.sleep(MODEL_LOAD_POLL_SECONDS)

        raise TimeoutError(
            f"Timed out waiting for '{model_name}' to unload"
        )
    def _load_model(self, model_name: str, cancel=None) -> None:
        resource_monitor.invalidate(self.router, model_name)
        started = time.monotonic()
        outcome = "failed"
        try:
            self._load_model_inner(model_name, cancel)
            outcome = "ok"
            resource_monitor.enqueue(("loaded", resource_monitor.identity(model_name, self.router)))
        finally:
            resource_monitor.report("model.load_s", time.monotonic()-started,
                                    identity=resource_monitor.identity(model_name, self.router), outcome=outcome)

    def _load_model_inner(self, model_name: str, cancel=None) -> None:
        if self.router:
            self.router.invalidate_reasoning_capabilities(model_name)
        if self.router and self.router.native:
            self.router.load(model_name, cancel=cancel)
            if not self._is_loaded(model_name):
                raise RuntimeError(f"Native server failed to load {model_name}")
            return
        print(
            f"{Fore.YELLOW}"
            f"[RESOURCE MANAGER] loading llama model: "
            f"{model_name}"
        )

        response = requests.post(
            f"{self.router_url}/models/load",
            json={"model": model_name},
            timeout=MODEL_OPERATION_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

        deadline = time.monotonic() + self.request_timeout

        while time.monotonic() < deadline:
            try:
                if self._is_loaded(model_name):
                    print(
                        f"{Fore.GREEN}"
                        f"[RESOURCE MANAGER] {model_name} loaded"
                    )
                    return

            except requests.RequestException as exc:
                print(
                    f"{Fore.YELLOW}"
                    f"[RESOURCE MANAGER] waiting for "
                    f"{model_name}: {exc}"
                )

            time.sleep(MODEL_SWITCH_POLL_SECONDS)

        raise TimeoutError(
            f"Timed out waiting for llama.cpp model "
            f"'{model_name}' to load."
        )

    def _release_models(self) -> None:
        """
        Unload any resident inference model.

        This is intentionally based on router state instead of only
        self.current_owner, because the router is the actual source
        of truth.
        """

        for model_name in self._resident_aliases():
            try:
                if self._is_loaded(model_name):
                    self._unload_model(model_name)
            except requests.RequestException as exc:
                print(
                    f"{Fore.RED}"
                    f"[RESOURCE MANAGER] error checking/unloading "
                    f"{model_name}: {exc}"
                )
                raise

        # Give the server time to tear down CUDA allocations.
        time.sleep(MODEL_SWITCH_POLL_SECONDS)

    # ============================================================
    # Model allocation
    # ============================================================

    def _allocate_assistant(self, cancel=None):
        # If Assistant already exists, simply adopt it.
        if self._is_loaded(self.assistant_model):
            self.current_owner = (GPUResource.OBSERVER if self.assistant_model == self.observer_model
                                  else GPUResource.ASSISTANT)
            print(
                f"{Fore.GREEN}"
                "[RESOURCE MANAGER] assistant already loaded"
            )
            return

        # Router state is authoritative if Python state is stale.
        if self._is_loaded(self.observer_model):
            self._release_models()

        self._load_model(self.assistant_model, cancel)
        self.current_owner = (GPUResource.OBSERVER if self.assistant_model == self.observer_model
                                  else GPUResource.ASSISTANT)

    def _allocate_observer(self, cancel=None):
        # If Observer already exists, simply adopt it.
        if self._is_loaded(self.observer_model):
            self.current_owner = GPUResource.OBSERVER
            print(
                f"{Fore.GREEN}"
                "[RESOURCE MANAGER] observer already loaded"
            )
            return

        # Router state is authoritative if Python state is stale.
        if self._is_loaded(self.assistant_model):
            self._release_models()

        self._load_model(self.observer_model, cancel)
        self.current_owner = GPUResource.OBSERVER

    def _release_current(self):
        # Release whatever is actually resident.
        self._release_models()

        self.current_owner = GPUResource.NONE

    def _resident_aliases(self):
        # Include previous selections: changing the alias must release old weights.
        return list(dict.fromkeys([self.assistant_model, self.observer_model] +
                    [item["id"] for item in self._get_models() if item.get("id")]))

    def select_model(self, alias):
        """Call with the inference lock held; selecting does not eagerly load weights."""
        with self.lock:
            if self._shared_agents_active and alias != self.assistant_model:
                raise RuntimeError("Drain workers before changing models")
            self.assistant_model = alias

    def reconcile(self):
        with self.lock:
            loaded = [alias for alias in self._resident_aliases() if self._is_loaded(alias)]
            if len(loaded) > 1:
                raise RuntimeError("Multiple router models are loaded: " + ", ".join(loaded))
            self.current_owner = (GPUResource.OBSERVER if loaded == [self.observer_model]
                                  else GPUResource.ASSISTANT if loaded else GPUResource.NONE)

    # ============================================================
    # Resource switching
    # ============================================================

    def acquire(self, resource: GPUResource | str, *, cancel=None):
        if isinstance(resource, str):
            try:
                resource = GPUResource(resource.lower())
            except ValueError as exc:
                raise ValueError(
                    f"Unknown resource: {resource!r}"
                ) from exc

        with self.lock:
            if self._agent_cleanup_failed:
                raise RuntimeError("Agent requests failed to drain; restart the backend before loading a model")
            if self._shared_agents_active and (
                    resource == GPUResource.ASSISTANT or
                    (resource == GPUResource.OBSERVER and self.assistant_model == self.observer_model)):
                return
            if self._shared_agents_active:
                raise RuntimeError("Shared agents own the assistant model; wait for their request lease")
            if resource == GPUResource.ASSISTANT and self.assistant_model == self.observer_model:
                resource = GPUResource.OBSERVER

            # ------------------------------------------------------------
            # Router is the source of truth.
            # If the requested resource is already resident,
            # adopt it instead of releasing/reloading it.
            # ------------------------------------------------------------

            if resource == GPUResource.ASSISTANT:
                if self._is_loaded(self.assistant_model):
                    self.current_owner = (GPUResource.OBSERVER if self.assistant_model == self.observer_model
                                  else GPUResource.ASSISTANT)
                    return

            elif resource == GPUResource.OBSERVER:
                if self._is_loaded(self.observer_model):
                    self.current_owner = GPUResource.OBSERVER
                    return
            elif resource == GPUResource.NONE:
                self._release_current()
                return

            # ------------------------------------------------------------
            # Requested resource is not already resident.
            # Perform the actual switch.
            # ------------------------------------------------------------

            self._release_current()

            if resource == GPUResource.ASSISTANT:
                return self._allocate_assistant(cancel)

            if resource == GPUResource.OBSERVER:
                return self._allocate_observer(cancel)

            raise RuntimeError(
                f"Unhandled resource: {resource}"
            )

    @contextmanager
    def shared_agent_batch(self, alias, required_slots, drain_timeout, cancel):
        """Keep assistant weights resident; HTTP clients bypass this owner lock.

        The lease releases the owner lock while active, permitting main inference
        on slot 0 of the same model. Ownership flags reject model switches.
        Independent worker sockets bypass the lock. Exit confirms all slots drained.
        """
        with self.lock:
            if self._agent_cleanup_failed or self._shared_agents_active:
                raise RuntimeError("Shared agents already active or cleanup requires a backend restart")
            if alias != self.assistant_model:
                raise ValueError("shared_model.alias must match the ResourceManager assistant model")
            if cancel.is_set():
                raise InterruptedError("Shared delegation cancelled")
            self.acquire(GPUResource.ASSISTANT, cancel=cancel)
            sessions = self.router.sessions
            sessions.open(alias, required_slots, cancel)
            self._shared_agents_active = True
        try:
            yield sessions
        finally:
            with self.lock:
                try:
                    sessions.close(drain_timeout)
                except BaseException:
                    self._agent_cleanup_failed = True
                    raise
                finally:
                    self._shared_agents_active = False
                    self.current_owner = (GPUResource.OBSERVER if self.assistant_model == self.observer_model
                                          else GPUResource.ASSISTANT)


resource_manager = ResourceManager()
