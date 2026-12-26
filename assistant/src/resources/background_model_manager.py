"""CPU-only resident model service; intentionally independent of GPU/router locks."""
import threading
import time


class BackgroundModelManager:
    def __init__(self, factory=None):
        self._lock = threading.RLock()
        self._factory = factory
        self._reranker = None
        self._closed = False

    def _load(self):
        if self._closed:
            raise RuntimeError("Background model manager is closed")
        if self._reranker is None:
            if self._factory is None:
                from resources.ettin_reranker import EttinReranker
                factory = EttinReranker
            else:
                factory = self._factory
            self._reranker = factory(device="cpu")
        return self._reranker

    def rerank(self, query, documents, top_n=None, *, cancel=None):
        if not documents or (cancel and cancel.is_set()):
            return []
        with self._lock:
            if cancel and cancel.is_set():
                return []
            start = time.monotonic()
            model = self._load()
            if cancel and cancel.is_set():
                return []
            result = model.rerank(query, documents, top_n=top_n, cancel=cancel)
            print(f"[CPU MEMORY] reranked {len(documents)} candidates in {time.monotonic()-start:.3f}s")
            return [] if cancel and cancel.is_set() else result

    def close(self):
        with self._lock:
            self._closed = True
            if self._reranker is not None:
                self._reranker.release()
                self._reranker = None


background_models = BackgroundModelManager()
