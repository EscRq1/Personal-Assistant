import gc
import threading
import time
from enum import Enum

import requests
from contextlib import contextmanager
from colorama import Fore


class GPUResource(str, Enum):
    NONE = "none"
    ASSISTANT = "assistant"
    OBSERVER = "observer"
    JINA = "jina"


class ResourceManager:
    """
    Central owner of GPU-heavy resources.

    Invariant:
        One working model, observer, or reranker
        owns the GPU group at a time.

    Shared agents use the assistant router model under shared_agent_batch();
    their HTTP requests run concurrently while model switching is excluded.
    Jina is loaded lazily and owned by this manager.
    """

    def __init__(
        self,
        router_url: str = "http://127.0.0.1:8080",
        assistant_model: str = "assistant",
        observer_model: str = "observer",
        request_timeout: int = 300,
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
        #   Jina creation/destruction
        #
        # Use RLock because some public methods call internal helpers
        # that may themselves touch manager state.
        self.lock = threading.RLock()

        # Jina is intentionally lazy-loaded.
        self._jina = None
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
            timeout=10,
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

                time.sleep(0.5)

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
            timeout=30,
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

            time.sleep(0.2)

        raise TimeoutError(
            f"Timed out waiting for '{model_name}' to unload"
        )
    def _load_model(self, model_name: str, cancel=None) -> None:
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
            timeout=30,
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

            time.sleep(0.5)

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
        time.sleep(0.5)

    # ============================================================
    # Jina
    # ============================================================

    def _create_jina(self):
        """
        Create the Jina reranker lazily.

        Import is deliberately local so importing the application
        does not immediately initialize a GPU model.
        """

        if self._jina is not None:
            return self._jina

        print(
            f"{Fore.YELLOW}"
            "[RESOURCE MANAGER] loading Jina reranker..."
        )

        from jina_reranker import JinaReranker

        self._jina = JinaReranker(
            device="cuda",
            max_query_length=256,
            max_doc_length=2048,
        )

        print(
            f"{Fore.GREEN}"
            "[RESOURCE MANAGER] Jina loaded"
        )

        return self._jina

    def _release_jina(self):
        if self._jina is None:
            return

        print("[RESOURCE MANAGER] Releasing Jina reranker...")

        import torch
        try:
            self._jina.release()
        finally:
            self._jina = None
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

            time.sleep(0.5)

        print("[RESOURCE MANAGER] Jina released")


        print(
            f"{Fore.GREEN}"
            "[RESOURCE MANAGER] Jina released"
        )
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

    def _allocate_jina(self):
        # Router is the source of truth.
        # Jina requires the inference model to release GPU memory.
        if any(self._is_loaded(model) for model in self._resident_aliases()):
            self._release_models()

        jina = self._create_jina()

        self.current_owner = GPUResource.JINA

        return jina

    def _release_current(self):
        # Release whatever is actually resident.
        self._release_models()

        if self._jina is not None:
            self._release_jina()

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
            elif resource == GPUResource.JINA:
                if (
                    self.current_owner == GPUResource.JINA
                    and self._jina is not None
                ):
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

            if resource == GPUResource.JINA:
                return self._allocate_jina()

            raise RuntimeError(
                f"Unhandled resource: {resource}"
            )

    def get_jina(self):
        """
        Return the currently resident Jina instance.

        This intentionally does NOT acquire Jina automatically.
        Call acquire(GPUResource.JINA) first.
        """

        with self.lock:
            if self.current_owner != GPUResource.JINA:
                raise RuntimeError(
                    "Jina is not the current GPU owner"
                )

            if self._jina is None:
                raise RuntimeError(
                    "Jina resource is marked active but not initialized"
                )

            return self._jina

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
            # Strata resolves the profile alias to its server model ID during load.
            model_id = self.router.payload({"model": alias})["model"] if self.router else alias
            with requests.Session() as http:
                http.trust_env = False
                with http.get(self.router_url + "/props", params={"model": model_id}, timeout=10) as response:
                    response.raise_for_status()
                    props = response.json()
                actual = props.get("total_slots")
                if type(actual) is not int or actual < required_slots:
                    raise RuntimeError(f"Assistant exposes {actual!r} slots. Configure at least {required_slots} "
                                       "in the active engine profile or reduce worker count in agents.json")
                slots = self._shared_slots(http, model_id, 10)
                if len(slots) < required_slots or any(item.get("is_processing") is not False for item in slots):
                    raise RuntimeError("Shared assistant slots must be observable and idle before delegation")
                self._shared_agents_active = True
                self.lock.release()
                try:
                    yield
                finally:
                    self.lock.acquire()
                    try:
                        deadline = time.monotonic() + drain_timeout
                        while True:
                            remaining = deadline - time.monotonic()
                            slots = self._shared_slots(http, model_id, max(0.1, min(5, remaining)))
                            if len(slots) >= required_slots and all(
                                    item.get("is_processing") is False for item in slots):
                                break
                            if remaining <= 0:
                                raise TimeoutError("Shared inference slots did not drain; restart the backend/router")
                            time.sleep(min(0.05, max(0, remaining)))
                    except BaseException:
                        self._agent_cleanup_failed = True
                        raise
                    finally:
                        self._shared_agents_active = False
                        self.current_owner = (GPUResource.OBSERVER if self.assistant_model == self.observer_model
                                  else GPUResource.ASSISTANT)

    def _shared_slots(self, http, alias, timeout):
        with http.get(self.router_url + "/slots", params={"model": alias}, timeout=timeout) as response:
            response.raise_for_status()
            value = response.json()
        if isinstance(value, dict):
            value = value.get("slots", value.get("data"))
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            raise RuntimeError("Unexpected shared /slots response; enable slot monitoring in the active engine")
        return value



resource_manager = ResourceManager()