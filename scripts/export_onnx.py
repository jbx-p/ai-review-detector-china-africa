"""Run ONCE on the machine that holds your fine-tuned model (needs torch, transformers, onnx, onnxruntime).

python export_onnx.py --hf-dir path/to/finetuned_distilbert --out model_dir --ai-index 1 --max-length 256 \
       --check-csv samples.csv     # optional: CSV with a 'text' column to verify FP32 vs INT8 agreement

BEFORE trusting --ai-index, read the id2label line this script prints and confirm it matches how you
encoded CG/OR labels during training.
"""
import argparse, json, os, shutil
import numpy as np, torch, onnxruntime as ort
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from onnxruntime.quantization import quantize_dynamic, QuantType

ap = argparse.ArgumentParser()
ap.add_argument("--hf-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ai-index", type=int, required=True); ap.add_argument("--max-length", type=int, default=256)
ap.add_argument("--threshold", type=float, default=0.5); ap.add_argument("--check-csv")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(a.hf_dir)
model = AutoModelForSequenceClassification.from_pretrained(a.hf_dir).eval()
print("id2label in saved model:", model.config.id2label, "| you set ai_index =", a.ai_index)

enc = tok(["example review text"], return_tensors="pt", padding=True, truncation=True, max_length=a.max_length)
names = [n for n in ("input_ids", "attention_mask") if n in enc]
torch.onnx.export(model, tuple(enc[n] for n in names), os.path.join(a.out, "model.onnx"),
                  input_names=names, output_names=["logits"], opset_version=17,
                  dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in names}, "logits": {0: "batch"}})
quantize_dynamic(os.path.join(a.out, "model.onnx"), os.path.join(a.out, "model.int8.onnx"), weight_type=QuantType.QInt8)

tok.save_pretrained(a.out)                     # writes tokenizer.json for fast tokenizers
json.dump({"max_length": a.max_length, "pad_id": tok.pad_token_id, "ai_index": a.ai_index,
           "threshold": a.threshold, "source_model": os.path.basename(os.path.abspath(a.hf_dir))},
          open(os.path.join(a.out, "detector_config.json"), "w"), indent=2)

if a.check_csv:                                 # parity: PyTorch vs ONNX fp32 vs INT8
    import pandas as pd
    texts = pd.read_csv(a.check_csv)["text"].astype(str).tolist()[:200]
    def torch_p(ts):
        e = tok(ts, return_tensors="pt", padding=True, truncation=True, max_length=a.max_length)
        with torch.no_grad(): return torch.softmax(model(**e).logits, -1)[:, a.ai_index].numpy()
    ref = np.concatenate([torch_p(texts[i:i+16]) for i in range(0, len(texts), 16)])
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from review_detector import AIReviewDetector
    for tag, prefer in (("fp32", False), ("int8", True)):
        d = AIReviewDetector(a.out, prefer_int8=prefer); p = d.predict_proba(texts)
        print(f"{tag}: max|dp|={np.abs(p-ref).max():.4f}  label agreement={((p>=.5)==(ref>=.5)).mean():.3%}")
print("done ->", a.out)
