"""Illustrative check on the manually collected China-Africa set.
CSV columns: text, label  (label: 'human' or 'ai').  Output is ILLUSTRATIVE (n is small, one author-built set),
not a validation sample; report it as such."""
import sys, pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from review_detector import AIReviewDetector
d = AIReviewDetector(sys.argv[1]); df = pd.read_csv(sys.argv[2])
df["p_ai"] = d.predict_proba(df["text"].astype(str).tolist())
pred = (df["p_ai"] >= d.threshold).map({True: "ai", False: "human"})
print(confusion_matrix(df["label"], pred, labels=["human", "ai"]))
print(classification_report(df["label"], pred, digits=3))
df.assign(pred=pred).to_csv("china_africa_predictions.csv", index=False)
print("wrote china_africa_predictions.csv (inspect the errors by hand: they are the interesting part)")
