"""Tests the wrapper (batching, order, softmax, threshold, input-name handling) with a tiny synthetic ONNX model.
This does NOT test your trained weights; it tests the code around them."""
import json, os, sys, tempfile, numpy as np, onnx
from onnx import helper, TensorProto as T
from tokenizers import Tokenizer, models, pre_tokenizers
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from review_detector import AIReviewDetector

d = tempfile.mkdtemp()
vocab = {"[PAD]": 0, "[UNK]": 1, "great": 2, "terrible": 3, "i": 4, "love": 5, "it": 6, "overall": 7, "seamless": 8}
tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")); tk.pre_tokenizer = pre_tokenizers.Whitespace(); tk.save(os.path.join(d, "tokenizer.json"))
# logits = [0, sum(mask * (id==8))*4 - 2]: 'seamless' present -> class 1 (AI) wins
ids = helper.make_tensor_value_info("input_ids", T.INT64, ["b", "s"]); am = helper.make_tensor_value_info("attention_mask", T.INT64, ["b", "s"])
out = helper.make_tensor_value_info("logits", T.FLOAT, ["b", 2])
nodes = [helper.make_node("Constant", [], ["c8"], value=helper.make_tensor("v", T.INT64, [], [8])),
         helper.make_node("Equal", ["input_ids", "c8"], ["eq"]), helper.make_node("Cast", ["eq"], ["eqf"], to=T.FLOAT),
         helper.make_node("ReduceSum", ["eqf", "ax"], ["has"], keepdims=1),
         helper.make_node("Constant", [], ["four"], value=helper.make_tensor("f", T.FLOAT, [], [4.0])),
         helper.make_node("Mul", ["has", "four"], ["s1"]),
         helper.make_node("Constant", [], ["z"], value=helper.make_tensor("z0", T.FLOAT, [1, 1], [0.0])),
         helper.make_node("Constant", [], ["two"], value=helper.make_tensor("t", T.FLOAT, [], [2.0])),
         helper.make_node("Sub", ["s1", "two"], ["s2"]), helper.make_node("Mul", ["has", "z"], ["zero"]),
         helper.make_node("Concat", ["zero", "s2"], ["logits"], axis=1)]
g = helper.make_graph(nodes, "tiny", [ids, am], [out], initializer=[helper.make_tensor("ax", T.INT64, [1], [1])])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 9; onnx.save(m, os.path.join(d, "model.onnx"))
json.dump({"max_length": 8, "pad_id": 0, "ai_index": 1, "threshold": 0.5}, open(os.path.join(d, "detector_config.json"), "w"))

det = AIReviewDetector(d)
texts = ["i love it", "overall seamless great", "terrible", "seamless", "great great great great great great great great great seamless"]
p = det.predict_proba(texts)
assert p.shape == (5,), p.shape
assert [x >= .5 for x in p] == [False, True, False, True, False], p     # last review is truncated at 8 tokens before 'seamless'
assert np.allclose(p, det.predict_proba(texts, batch_size=1)), "batch size must not change results"
assert np.allclose(p[:2], det.predict_proba(texts[:2][::-1])[::-1]), "order must be preserved"
lab = det.predict(texts)
assert lab[1]["label"] == "AI-generated" and lab[0]["label"] == "human-written"
assert det.predict([None, ""])[0]["label"] == "human-written"
print("all plumbing tests passed", np.round(p, 3))
