import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_OFF"] = "True"
os.environ["POSTHOG_DISABLED"] = "1"

import torch
from transformers import AutoModel

class JinaReranker:
    """
    Resident Jina Reranker v3.

    CPU-resident reranker, independent of CUDA and the inference router.
    """

    def __init__(
        self,
        model_name="jinaai/jina-reranker-v3",
        device="cpu",
        max_query_length=512,
        max_doc_length=2048,
    ):
        self.model_name = model_name
        self.device = device
        self.max_query_length = max_query_length
        self.max_doc_length = max_doc_length

        print("[Jina] Loading reranker...")

        if device != "cpu":
            raise ValueError("Background reranker must run on CPU")
        # Bound intra-op threads so CPU expert offload and model loading retain headroom.
        threads = max(1, min(os.cpu_count() or 1, int(os.getenv("ASSISTANT_RERANK_THREADS", "4"))))
        torch.set_num_threads(threads)
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.float32,
        )

        self.model.to(self.device)
        self.model.eval()

        print(
            f"[Jina] Loaded on CPU ({threads} threads)"
        )
        
    @torch.inference_mode()
    def rerank(self, query, documents, top_n=None):
        if not documents:
            return []

        results = self.model.rerank(
            query,
            documents,
            top_n=top_n or len(documents),
            max_query_length=self.max_query_length,
            max_doc_length=self.max_doc_length,
        )

        return results
    def release(self):
        if self.model is not None:
            del self.model
            self.model = None
