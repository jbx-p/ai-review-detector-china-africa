"""Cross-validated retraining test (plain PyTorch, no Trainer).

Question: does adding a small number of modern, in-domain review pairs
(China-Africa platforms) to the trained detector improve detection of
modern AI reviews it has never seen?

Design: the 150 human/AI pairs in china_africa.csv are split into K folds
BY PAIR. For each fold the already-trained DistilBERT is fine-tuned on
(a) a replay sample of the original Salminen data and (b) the training pairs,
then scored on the held-out pairs. Every review is therefore scored once by a
model that never saw it or its partner. Output: cv_predictions.csv.
"""
import argparse, random, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True, help="HF folder of the trained DistilBERT")
p.add_argument("--orig-csv", required=True, help="fake_reviews_dataset.csv (label OR/CG, text_)")
p.add_argument("--test-csv", default="china_africa.csv")
p.add_argument("--out", default="cv_predictions.csv")
p.add_argument("--folds", type=int, default=5)
p.add_argument("--replay", type=int, default=1000, help="original rows mixed into each fold's training")
p.add_argument("--oversample", type=int, default=3, help="repeat each new-domain training review this many times")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--max-len", type=int, default=256)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--normalize-style", action="store_true",
               help="strip surface style (case, punctuation, digits, emoji, non-ASCII) from every text before training and scoring")
p.add_argument("--smoke", action="store_true", help="1 fold, 1 epoch, tiny replay: checks that everything runs")
a = p.parse_args()
if a.smoke:
    a.folds, a.epochs, a.replay = 2, 1, 100

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

# ---- data ----
import re as _re
def _norm(t):
    t = str(t).lower().encode("ascii", "ignore").decode()
    t = _re.sub(r"\d+", " ", t)
    t = _re.sub(r"[^a-z' ]+", " ", t)
    return _re.sub(r"\s+", " ", t).strip()

ca = pd.read_csv(a.test_csv)
assert len(ca) % 2 == 0
n = len(ca) // 2
assert (ca.label[:n] == "human").all() and (ca.label[n:] == "ai").all(), "expected humans first, then AI in the same order"
ca["pair"] = np.arange(len(ca)) % n
ca["y"] = (ca.label == "ai").astype(int)

orig = pd.read_csv(a.orig_csv)[["label", "text_"]].dropna().drop_duplicates("text_")
orig["y"] = (orig.label == "CG").astype(int)
orig = orig.rename(columns={"text_": "text"})
if a.normalize_style:
    ca["text"] = ca.text.map(_norm); orig["text"] = orig.text.map(_norm)
    print("style normalisation ON: example ->", ca.text.iloc[0][:80])
per = a.replay // 2
rep = pd.concat([orig[orig.y == 0].sample(per, random_state=a.seed),
                 orig[orig.y == 1].sample(per, random_state=a.seed)])
rest = orig.drop(rep.index)
chk = pd.concat([rest[rest.y == 0].sample(100, random_state=1), rest[rest.y == 1].sample(100, random_state=1)])

rng = np.random.RandomState(a.seed)
pairs = rng.permutation(n)
fold_of = {int(pr): i % a.folds for i, pr in enumerate(pairs)}
ca["fold"] = ca.pair.map(fold_of)

tok = AutoTokenizer.from_pretrained(a.model_dir)

def batches(texts, ys, bs, shuffle):
    idx = list(range(len(texts)))
    if shuffle: random.shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok([texts[k] for k in j], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        yield {k: enc[k].to(dev) for k in ("input_ids", "attention_mask")}, torch.tensor([ys[k] for k in j]).to(dev)

@torch.no_grad()
def score(model, texts):
    model.eval(); out = []
    order = np.argsort([len(t) for t in texts])
    for inp, _ in batches([texts[i] for i in order], [0] * len(texts), 64, False):
        out.append(torch.softmax(model(**inp).logits, -1)[:, 1].cpu().numpy())
    s = np.concatenate(out); res = np.empty_like(s); res[order] = s
    return res

result = []
for f in range(a.folds):
    t0 = time.time()
    tr = ca[ca.fold != f]; te = ca[ca.fold == f]
    train = pd.concat([rep] + [tr[["text", "y"]]] * a.oversample).sample(frac=1, random_state=a.seed + f)
    texts, ys = train.text.tolist(), train.y.tolist()
    model = AutoModelForSequenceClassification.from_pretrained(a.model_dir).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(texts) + a.batch - 1) // a.batch)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    for ep in range(a.epochs):
        tot = 0; k = 0
        for inp, y in batches(texts, ys, a.batch, True):
            model.train()
            loss = model(**inp, labels=y).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item(); k += 1
        print(f"fold {f} epoch {ep+1}/{a.epochs} loss {tot/k:.4f}", flush=True)
    te = te.copy(); te["p_ai"] = score(model, te.text.tolist())
    pc = score(model, chk.text.tolist())
    acc_orig = ((pc >= 0.5).astype(int) == chk.y.values).mean()
    acc_new = ((te.p_ai >= 0.5).astype(int) == te.y).mean()
    print(f"fold {f}: held-out China-Africa acc {acc_new:.3f} | original-data check acc {acc_orig:.3f} | {time.time()-t0:.0f}s", flush=True)
    te["orig_check_acc"] = acc_orig
    result.append(te)
    del model, opt

r = pd.concat(result).sort_index()
r["pred"] = np.where(r.p_ai >= 0.5, "ai", "human")
r.to_csv(a.out, index=False, encoding="utf-8")
print("\nOut-of-fold results (each review scored by a model that never saw it or its pair)")
print(confusion_matrix(r.label, r.pred, labels=["human", "ai"]))
print(classification_report(r.label, r.pred, digits=3))
print("AUC:", round(roc_auc_score(r.y, r.p_ai), 4))
print("mean accuracy on original-data check:", round(r.groupby("fold").orig_check_acc.first().mean(), 3))
print("wrote", a.out)
