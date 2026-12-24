"""Inference wrapper for the fine-tuned DistilBERT / RoBERTa review classifier.

Runtime needs only: onnxruntime, tokenizers, numpy (no PyTorch).
Model folder layout (written by export_onnx.py):
    model.onnx | model.int8.onnx   exported (and optionally quantized) network
    tokenizer.json                 fast-tokenizer file from the fine-tuned model
    detector_config.json           max_length, pad_id, ai_index, threshold
"""
import json, os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class AIReviewDetector:
    def __init__(self, model_dir, prefer_int8=True, threshold=None, num_threads=None):
        cfg = json.load(open(os.path.join(model_dir, "detector_config.json")))
        self.max_length = int(cfg["max_length"])
        self.pad_id = int(cfg["pad_id"])
        self.ai_index = int(cfg["ai_index"])          # which logit means "AI-generated"
        self.threshold = float(threshold if threshold is not None else cfg.get("threshold", 0.5))

        int8 = os.path.join(model_dir, "model.int8.onnx")
        fp32 = os.path.join(model_dir, "model.onnx")
        path = int8 if (prefer_int8 and os.path.exists(int8)) else fp32
        self.model_file = os.path.basename(path)

        opts = ort.SessionOptions()
        if num_threads:
            opts.intra_op_num_threads = int(num_threads)
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.max_length)
        self.tok.no_padding()

    def _run(self, encodings):
        n = max(len(e.ids) for e in encodings)
        ids = np.full((len(encodings), n), self.pad_id, dtype=np.int64)
        mask = np.zeros((len(encodings), n), dtype=np.int64)
        for r, e in enumerate(encodings):
            ids[r, :len(e.ids)] = e.ids
            mask[r, :len(e.ids)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        feed = {k: v for k, v in feed.items() if k in self.input_names}
        logits = self.session.run(None, feed)[0]
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return p[:, self.ai_index]

    def predict_proba(self, texts, batch_size=32):
        """Probability that each review is AI-generated (same order as input)."""
        texts = [t if isinstance(t, str) else "" for t in texts]
        encs = self.tok.encode_batch(texts)
        order = np.argsort([len(e.ids) for e in encs])      # length-sorted batches = less padding
        out = np.zeros(len(texts), dtype=np.float64)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            out[idx] = self._run([encs[i] for i in idx])
        return out

    def predict(self, texts, batch_size=32):
        p = self.predict_proba(texts, batch_size)
        return [{"p_ai": float(x), "label": "AI-generated" if x >= self.threshold else "human-written"} for x in p]
