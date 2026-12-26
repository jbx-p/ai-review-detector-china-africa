"""Surface-feature baseline on the same cross-validation folds as the fine-tuned model.

Why: if cheap features (punctuation, emoji, capitalisation, digits, non-ASCII characters) separate
the real reviews from the AI reviews almost as well as DistilBERT, then part of the fine-tuned
accuracy reflects style, not AI authorship. This script measures how much.

Input : cv_predictions.csv written by retrain_cv.py (needs columns text,label,pair,y,fold,p_ai)
Output: printed table (and --out json)

    python scripts/stylometric_baseline.py cv_predictions.csv --out results/stylometric_baseline.json
"""
import argparse, json, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--out", default=None); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
cv = pd.read_csv(a.csv).reset_index(drop=True)
y = cv.y.values
EMO = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2764]")

def feats(s):
    s = str(s)
    return dict(excl=s.count("!"), q=s.count("?"), comma=s.count(","), period=s.count("."),
                ellipsis=len(re.findall(r"\.\.+", s)), emoji=len(EMO.findall(s)), apostrophe=s.count("'"),
                paren=s.count("("), colon_semi=s.count(":") + s.count(";"),
                ends_punct=int(s.strip()[-1:] in ".!?"), starts_cap=int(s[:1].isupper()),
                caps_ratio=sum(c.isupper() for c in s) / max(len(s), 1), non_ascii=sum(ord(c) > 127 for c in s),
                digits=sum(c.isdigit() for c in s))

X = pd.DataFrame([feats(t) for t in cv.text])
SETS = {
    "A punctuation and emoji counts": ["excl", "q", "comma", "period", "ellipsis", "emoji"],
    "B broader surface features": [c for c in X.columns if c != "digits"],
    "C all surface features": list(X.columns),
}

def oof(Z):
    p = np.zeros(len(Z))
    for k in sorted(cv.fold.unique()):
        te = cv.fold.values == k
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(Z[~te], y[~te]); p[te] = m.predict_proba(Z[te])[:, 1]
    return p

rng = np.random.default_rng(0); pairs = cv.pair.unique()
by_pair = {q: np.where(cv.pair.values == q)[0] for q in pairs}
def ci(p):
    acc, auc = [], []
    for _ in range(a.boot):
        idx = np.concatenate([by_pair[q] for q in rng.choice(pairs, len(pairs))])
        acc.append(accuracy_score(y[idx], p[idx] >= .5)); auc.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(auc, [2.5, 97.5])

res = {}
def report(name, p):
    (a1, a2), (u1, u2) = ci(p)
    res[name] = dict(accuracy=round(accuracy_score(y, p >= .5), 3), acc_ci=[round(a1, 3), round(a2, 3)],
                     auc=round(roc_auc_score(y, p), 3), auc_ci=[round(u1, 3), round(u2, 3)])
    print(f"{name:34s} acc {res[name]['accuracy']:.3f} [{a1:.3f},{a2:.3f}]  AUC {res[name]['auc']:.3f} [{u1:.3f},{u2:.3f}]")

print("Group rates, share of reviews with the feature (human vs AI):")
for c in ["excl", "emoji", "non_ascii", "digits", "ellipsis", "paren"]:
    print(f"  {c:10s} human {int((X[c][cv.label=='human']>0).sum()):3d}  AI {int((X[c][cv.label=='ai']>0).sum()):3d}")
print(f"  ends with . ! ?  human {int(X.ends_punct[cv.label=='human'].sum())}  AI {int(X.ends_punct[cv.label=='ai'].sum())}\n")

pB = None
for name, cols in SETS.items():
    p = oof(X[cols].values); report(name, p)
    if name.startswith("B"): pB = p
report("Fine-tuned DistilBERT (reference)", cv.p_ai.values)
lg = np.log(np.clip(cv.p_ai, 1e-6, 1 - 1e-6) / (1 - np.clip(cv.p_ai, 1e-6, 1 - 1e-6)))
report("B + fine-tuned score", oof(np.column_stack([X[SETS['B broader surface features']].values, lg])))

wrong = (pB >= .5) != y
print(f"\nReviews the surface model gets wrong: {int(wrong.sum())}; fine-tuned model correct on {((cv.p_ai.values>=.5)==y)[wrong].mean():.3f} of them")

# pairs whose two reviews look alike on the main surface cues
n = int(cv.pair.nunique()); h, ai = X.iloc[:n].reset_index(drop=True), X.iloc[n:].reset_index(drop=True)
m = ((h.ends_punct == ai.ends_punct) & (h.starts_cap == ai.starts_cap) & (h.emoji == 0) & (ai.emoji == 0)
     & (h.non_ascii == 0) & (ai.non_ascii == 0) & (h.excl == 0) & (ai.excl == 0)).values
idx = np.where(m)[0]; sub = np.concatenate([idx, idx + n])
ok = ((cv.p_ai.values >= .5) == y)
bs = [ (ok[:n][s].mean() + ok[n:][s].mean()) / 2 for s in (rng.choice(idx, len(idx)) for _ in range(a.boot))]
res["style_matched_pairs"] = dict(pairs=int(m.sum()), finetuned_accuracy=round((ok[:n][idx].mean() + ok[n:][idx].mean()) / 2, 3),
                                   ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                                   finetuned_auc=round(roc_auc_score(y[sub], cv.p_ai.values[sub]), 3),
                                   surface_model_auc=round(roc_auc_score(y[sub], pB[sub]), 3))
print("\nStyle-matched pairs (same ending punctuation and initial capital, no emoji, non-ASCII or '!' in either review):")
print(" ", res["style_matched_pairs"])
if a.out:
    json.dump(res, open(a.out, "w"), indent=2); print("wrote", a.out)
