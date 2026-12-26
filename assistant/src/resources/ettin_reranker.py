"""Offline, CPU-only INT8 Ettin cross-encoder.

The published ONNX backbone is followed by the original CLS pooling,
Dense/GELU, LayerNorm and Dense scoring head. No Sentence Transformers or
Optimum dependency is needed.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

DEFAULT_RERANK_THREADS = "4"
DEFAULT_RERANK_BATCH_SIZE = "8"
DEFAULT_RERANK_MAX_LENGTH = "512"
MAX_RERANK_BATCH_SIZE = 24
MIN_RERANK_MAX_LENGTH = 64
MAX_RERANK_MAX_LENGTH = 7999

MODEL_ID = "cross-encoder/ettin-reranker-32m-v1"
MODEL_REVISION = "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd"
DEFAULT_THRESHOLD = 5.0


def relevance_threshold():
    """Raw teacher-distilled score, not a probability; tune on local recall data."""
    value = float(os.getenv("ASSISTANT_RERANK_THRESHOLD", str(DEFAULT_THRESHOLD)))
    if not math.isfinite(value):
        raise ValueError("ASSISTANT_RERANK_THRESHOLD must be finite")
    return value


def model_filename():
    variant = os.getenv("ASSISTANT_RERANK_VARIANT", "avx512_vnni")
    if variant not in {"avx512_vnni", "avx512", "avx2", "arm64"}:
        raise ValueError("Unsupported ASSISTANT_RERANK_VARIANT")
    prefix = "quint8" if variant == "avx2" else "qint8"
    return f"onnx/model_{prefix}_{variant}.onnx"


class EttinHead:
    """Evaluate the released FP32 scoring layers using safe tensor files."""
    def __init__(self, directory):
        import numpy as np
        from safetensors.numpy import load_file

        def load(module, bias):
            tensors = load_file(str(directory / module / "model.safetensors"))
            # Module implementations may prefix parameter names (e.g. linear.weight).
            def parameter(name):
                matches = [v for k, v in tensors.items() if k.rsplit(".", 1)[-1] == name]
                if len(matches) != 1:
                    raise ValueError(f"Unexpected Ettin {module} {name} parameters")
                value = np.asarray(matches[0], dtype=np.float32)
                if not np.isfinite(value).all():
                    raise ValueError(f"Non-finite Ettin {module} weights")
                return value
            if len(tensors) != (2 if bias else 1):
                raise ValueError(f"Unexpected number of Ettin {module} parameters")
            return parameter("weight"), parameter("bias") if bias else None

        self.dense, _ = load("2_Dense", False)
        self.norm_weight, self.norm_bias = load("3_LayerNorm", True)
        self.output, self.output_bias = load("4_Dense", True)
        if self.dense.ndim != 2 or self.dense.shape[0] != self.dense.shape[1]:
            raise ValueError("Invalid Ettin dense layer dimensions")
        self.dimension = self.dense.shape[0]
        if (self.norm_weight.shape != (self.dimension,) or
                self.norm_bias.shape != (self.dimension,) or
                self.output.shape != (1, self.dimension) or
                self.output_bias.shape != (1,)):
            raise ValueError("Invalid Ettin scoring head dimensions")

    def __call__(self, hidden):
        import numpy as np
        hidden = np.asarray(hidden, dtype=np.float32)
        if hidden.ndim != 3 or hidden.shape[1] < 1 or hidden.shape[2] != self.dimension:
            raise ValueError("Unexpected Ettin ONNX hidden state shape")
        # CLS pooling, bias-free linear projection, exact GELU, LayerNorm
        # (PyTorch default eps=1e-5), and final linear regression.
        values = np.einsum("bi,oi->bo", hidden[:, 0, :], self.dense)
        erf = np.fromiter((math.erf(float(x) / math.sqrt(2)) for x in values.flat),
                          dtype=np.float32, count=values.size).reshape(values.shape)
        values = values * (0.5 * (1.0 + erf))
        centered = values - values.mean(axis=1, keepdims=True)
        values = centered / np.sqrt((centered * centered).mean(axis=1, keepdims=True) + 1e-5)
        values = values * self.norm_weight + self.norm_bias
        return (np.einsum("bi,oi->bo", values, self.output) + self.output_bias).reshape(-1)


class EttinReranker:
    def __init__(self, device="cpu", *, local_files_only=True):
        if device != "cpu":
            raise ValueError("Background reranker must run on CPU")
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        threads = max(1, min(os.cpu_count() or 1, int(os.getenv("ASSISTANT_RERANK_THREADS", DEFAULT_RERANK_THREADS))))
        self.batch_size = max(1, min(MAX_RERANK_BATCH_SIZE, int(os.getenv("ASSISTANT_RERANK_BATCH_SIZE", DEFAULT_RERANK_BATCH_SIZE))))
        self.max_length = max(MIN_RERANK_MAX_LENGTH, min(MAX_RERANK_MAX_LENGTH, int(os.getenv("ASSISTANT_RERANK_MAX_LENGTH", DEFAULT_RERANK_MAX_LENGTH))))
        filename = model_filename()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        started = time.perf_counter()
        # Only cache the selected INT8 backbone, tokenizer and tiny scoring layers.
        # The pinned revision keeps the backbone and head from different versions
        # from accidentally being mixed.
        files = [filename, "config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "1_Pooling/config.json"]
        for module in ("2_Dense", "3_LayerNorm", "4_Dense"):
            files.extend([f"{module}/config.json", f"{module}/model.safetensors"])
        directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                            allow_patterns=files, local_files_only=local_files_only))
        pooling = json.loads((directory / "1_Pooling/config.json").read_text())
        if pooling.get("pooling_mode") != "cls":
            raise ValueError("Unexpected Ettin pooling configuration")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False,
        )
        self.head = EttinHead(directory)
        self.session = ort.InferenceSession(str(directory / filename), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {value.name: value.type for value in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.inputs.keys():
            raise ValueError("Unexpected Ettin ONNX inputs")
        if "last_hidden_state" not in {value.name for value in self.session.get_outputs()}:
            raise ValueError("Ettin ONNX backbone does not expose last_hidden_state")
        print(f"[Ettin] loaded {filename} device=cpu threads={threads} "
              f"max_length={self.max_length} batch_size={self.batch_size} "
              f"elapsed={time.perf_counter()-started:.3f}s", flush=True)

    def _predict(self, query, batch):
        import numpy as np
        encoded = self.tokenizer([query] * len(batch), batch, padding=True,
                                 truncation=True, max_length=self.max_length,
                                 return_tensors="np")
        feed = {}
        for name, kind in self.inputs.items():
            if kind not in {"tensor(int64)", "tensor(int32)"}:
                raise ValueError(f"Unexpected Ettin ONNX input type: {name} {kind}")
            dtype = np.int64 if kind == "tensor(int64)" else np.int32
            if name in encoded:
                value = encoded[name]
            elif name == "token_type_ids":
                value = np.zeros_like(encoded["input_ids"])
            elif name == "position_ids":
                value = np.broadcast_to(np.arange(encoded["input_ids"].shape[1]),
                                        encoded["input_ids"].shape)
            else:
                raise ValueError(f"Unsupported Ettin ONNX input: {name}")
            feed[name] = np.ascontiguousarray(value, dtype=dtype)
        hidden = self.session.run(["last_hidden_state"], feed)[0]
        return self.head(hidden)

    def rerank(self, query, documents, top_n=None, *, cancel=None):
        if not documents or (cancel and cancel.is_set()):
            return []
        ranked = []
        for start in range(0, len(documents), self.batch_size):
            if cancel and cancel.is_set():
                return []
            batch = documents[start:start+self.batch_size]
            scores = self._predict(query, batch)
            if len(scores) != len(batch):
                raise RuntimeError("Ettin returned an unexpected number of scores")
            for offset, score in enumerate(scores):
                value = float(score)
                if not math.isfinite(value):
                    raise RuntimeError("Ettin returned a non-finite score")
                ranked.append({"index": start+offset, "document": batch[offset],
                               "relevance_score": value})
        if cancel and cancel.is_set():
            return []
        ranked.sort(key=lambda row: (-row["relevance_score"], row["index"]))
        return ranked if top_n is None else ranked[:max(0, top_n)]

    def release(self):
        self.session = None
        self.tokenizer = None
        self.head = None


def main():
    """Explicit one-time download and/or offline workstation smoke benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Allow Hub downloads for the selected INT8 variant")
    args = parser.parse_args()
    model = EttinReranker(local_files_only=not args.download)
    try:
        query = "Which planet is known as the Red Planet?"
        docs = ["Mars is called the Red Planet because of iron oxide on its surface.",
                "This document explains how to configure a Python virtual environment.",
                "Saturn is famous for its rings.",
                "A recipe for baking bread in a Dutch oven."]
        result = model.rerank(query, docs)
        print("Sanity scores:", [(row["index"], round(row["relevance_score"], 3)) for row in result])
        if result[0]["index"] != 0:
            raise RuntimeError("Ettin smoke test: expected Mars to rank first")
        candidates = [doc * 16 for doc in docs] * 6
        for run in range(3):
            started = time.perf_counter()
            model.rerank(query, candidates)
            print(f"[Ettin] warm run {run+1}: {len(candidates)} pairs in "
                  f"{time.perf_counter()-started:.3f}s")
    finally:
        model.release()


if __name__ == "__main__":
    main()
