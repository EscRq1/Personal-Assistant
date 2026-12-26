"""Direct ONNX model contract tests, without downloading model weights."""
import math
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant" / "src"))
from resources.ettin_reranker import EttinHead, EttinReranker, MODEL_REVISION, model_filename, relevance_threshold
from resources.background_model_manager import BackgroundModelManager


class EttinTests(unittest.TestCase):
    def setup_mock(self, **env):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "1_Pooling").mkdir()
        (directory / "1_Pooling/config.json").write_text('{"pooling_mode":"cls"}')
        session = Mock()
        session.return_value.get_inputs.return_value = [
            SimpleNamespace(name="input_ids", type="tensor(int64)"),
            SimpleNamespace(name="attention_mask", type="tensor(int64)"),
        ]
        session.return_value.get_outputs.return_value = [SimpleNamespace(name="last_hidden_state")]
        ort = SimpleNamespace(SessionOptions=Mock(), InferenceSession=session,
                              ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0))
        snapshot = Mock(return_value=str(directory))
        tokenizer = Mock()
        head = self.enterContext(patch("resources.ettin_reranker.EttinHead"))
        self.enterContext(patch.dict(sys.modules, {"onnxruntime": ort,
            "huggingface_hub": SimpleNamespace(snapshot_download=snapshot),
            "transformers": SimpleNamespace(AutoTokenizer=tokenizer)}))
        self.enterContext(patch.dict(os.environ, {"ASSISTANT_RERANK_THREADS": "4",
            "ASSISTANT_RERANK_BATCH_SIZE": "2", "ASSISTANT_RERANK_MAX_LENGTH": "512",
            "ASSISTANT_RERANK_VARIANT": "avx512_vnni", "ASSISTANT_RERANK_THRESHOLD": "5", **env}))
        return ort, snapshot, tokenizer, head

    def test_cpu_offline_int8_config(self):
        ort, snapshot, tokenizer, head = self.setup_mock()
        model = EttinReranker()
        kwargs = snapshot.call_args.kwargs
        self.assertEqual(snapshot.call_args.args, ("cross-encoder/ettin-reranker-32m-v1",))
        self.assertEqual(kwargs["revision"], MODEL_REVISION)
        self.assertTrue(kwargs["local_files_only"])
        self.assertIn("onnx/model_qint8_avx512_vnni.onnx", kwargs["allow_patterns"])
        self.assertNotIn("model.safetensors", kwargs["allow_patterns"])
        for module in ("2_Dense", "3_LayerNorm", "4_Dense"):
            self.assertIn(f"{module}/model.safetensors", kwargs["allow_patterns"])
        self.assertTrue(tokenizer.from_pretrained.call_args.kwargs["local_files_only"])
        self.assertFalse(tokenizer.from_pretrained.call_args.kwargs["trust_remote_code"])
        self.assertEqual(model.max_length, 512)
        options = ort.InferenceSession.call_args.kwargs
        self.assertEqual(options["providers"], ["CPUExecutionProvider"])
        self.assertEqual(options["sess_options"].inter_op_num_threads, 1)
        self.assertEqual(options["sess_options"].intra_op_num_threads, min(os.cpu_count() or 1, 4))
        model.release()
        self.assertIsNone(model.session)
        self.assertIsNone(model.head)

    def test_download_and_variant(self):
        _, snapshot, _, _ = self.setup_mock(ASSISTANT_RERANK_VARIANT="avx2")
        EttinReranker(local_files_only=False)
        self.assertFalse(snapshot.call_args.kwargs["local_files_only"])
        self.assertEqual(model_filename(), "onnx/model_quint8_avx2.onnx")
        with patch.dict(os.environ, ASSISTANT_RERANK_VARIANT="float32"):
            with self.assertRaises(ValueError):
                model_filename()

    def test_pair_tokenization_and_onnx_feeds(self):
        ort, _, tokenizer, head = self.setup_mock()
        model = EttinReranker()
        tokenizer.from_pretrained.return_value.return_value = {
            "input_ids": np.array([[1, 2], [1, 3]], dtype=np.int32),
            "attention_mask": np.ones((2, 2), dtype=np.int32),
        }
        hidden = np.zeros((2, 2, 3), dtype=np.float32)
        ort.InferenceSession.return_value.run.return_value = [hidden]
        head.return_value.return_value = np.array([7.0, 8.0])
        result = model.rerank("q", ["a", "b"])
        self.assertEqual([r["index"] for r in result], [1, 0])
        args = tokenizer.from_pretrained.return_value.call_args
        self.assertEqual(args.args, (["q", "q"], ["a", "b"]))
        self.assertEqual(args.kwargs["max_length"], 512)
        self.assertTrue(args.kwargs["padding"])
        self.assertTrue(args.kwargs["truncation"])
        self.assertEqual(args.kwargs["return_tensors"], "np")
        outputs, feed = ort.InferenceSession.return_value.run.call_args.args
        self.assertEqual(outputs, ["last_hidden_state"])
        self.assertEqual(feed["input_ids"].dtype, np.int64)
        self.assertIs(head.return_value.call_args.args[0], hidden)

    def test_raw_score_order_batch_and_duplicate_documents(self):
        self.setup_mock()
        model = EttinReranker()
        with patch.object(model, "_predict", side_effect=[[-2.5, 8.4], [12.0, 8.4], [0.0]]) as predict:
            result = model.rerank("q", ["duplicate", "b", "duplicate", "c", "d"], top_n=3)
        self.assertEqual([r["index"] for r in result], [2, 1, 3])
        self.assertEqual([r["relevance_score"] for r in result], [12.0, 8.4, 8.4])
        self.assertEqual(predict.call_count, 3)
        self.assertEqual(predict.call_args_list[0].args, ("q", ["duplicate", "b"]))

    def test_cancel_between_batches_and_resident_reuse(self):
        ort, _, _, _ = self.setup_mock()
        event = threading.Event()
        def predict(*args, **kwargs):
            event.set()
            return [1.0, 2.0]
        with patch.object(EttinReranker, "_predict", side_effect=predict) as infer:
            bg = BackgroundModelManager()
            self.assertEqual(bg.rerank("q", ["a", "b", "c"], cancel=event), [])
            self.assertEqual(infer.call_count, 1)
            event.clear()
            infer.side_effect = None
            infer.return_value = [8.0]
            self.assertEqual(bg.rerank("q2", ["a"])[0]["relevance_score"], 8.0)
            ort.InferenceSession.assert_called_once()
            bg.close()

    def test_reject_invalid_model_outputs(self):
        self.setup_mock()
        model = EttinReranker()
        for values in ([float("nan")], [], [1., 2.]):
            with patch.object(model, "_predict", return_value=values):
                with self.assertRaises(RuntimeError):
                    model.rerank("q", ["a"])

    def test_score_cutoff_is_configurable_and_finite(self):
        self.setup_mock(ASSISTANT_RERANK_THRESHOLD="7.5")
        self.assertEqual(relevance_threshold(), 7.5)
        with patch.dict(os.environ, ASSISTANT_RERANK_THRESHOLD="nan"):
            with self.assertRaises(ValueError):
                relevance_threshold()

    def test_scoring_head_matches_independent_scalar_calculation(self):
        weights = {
            "2_Dense": {"linear.weight": np.array([[2., 1.], [0., 1.]], dtype=np.float32)},
            "3_LayerNorm": {"norm.weight": np.array([.5, 2.]), "norm.bias": np.array([1., -1.])},
            "4_Dense": {"linear.weight": np.array([[3., 4.]]), "linear.bias": np.array([0.2])},
        }
        mock_load = Mock(side_effect=lambda filename: weights[Path(filename).parent.name])
        with patch.dict(sys.modules, {"safetensors.numpy": SimpleNamespace(load_file=mock_load)}):
            head = EttinHead(Path("/model"))
        def calculate(x, y):
            vals = [2*x+y, y]
            gelu = [v*.5*(1+math.erf(v/math.sqrt(2))) for v in vals]
            mean = sum(gelu)/2
            variance = sum((v-mean)**2 for v in gelu)/2
            a, b = [(v-mean)/math.sqrt(variance+1e-5) for v in gelu]
            return 3*(a*.5+1) + 4*(b*2-1) + .2
        # Non-CLS token contents must not affect the output.
        hidden = np.array([[[1., -1.], [500., 500.]], [[-2., 3.], [200., -500.]]])
        np.testing.assert_allclose(head(hidden), [calculate(1, -1), calculate(-2, 3)], atol=1e-5)
        with self.assertRaises(ValueError):
            head(np.zeros((2, 2, 3)))


if __name__ == "__main__":
    unittest.main()
