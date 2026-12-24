"""Batch triage: score a CSV of reviews and split them into three queues.
Usage: python score_reviews.py model_dir_adapted reviews_in.csv [--review-at 0.5] [--auto-at 0.99]
Input CSV needs a 'text' column. Output: scored_reviews.csv with columns p_ai and queue:
  publish        p_ai below --review-at
  human_review   p_ai between --review-at and --auto-at   (a moderator reads these)
  priority_check p_ai at or above --auto-at               (read first; still a human decision)
No review is deleted automatically."""
import argparse, time, pandas as pd
from review_detector import AIReviewDetector
ap = argparse.ArgumentParser()
ap.add_argument("model_dir"); ap.add_argument("csv")
ap.add_argument("--review-at", type=float, default=0.5)
ap.add_argument("--auto-at", type=float, default=0.99)
a = ap.parse_args()
det = AIReviewDetector(a.model_dir)
df = pd.read_csv(a.csv); t0 = time.time()
df["p_ai"] = det.predict_proba(df["text"].astype(str).tolist())
df["queue"] = pd.cut(df.p_ai, [-1, a.review_at, a.auto_at, 2], right=False,
                     labels=["publish", "human_review", "priority_check"])
df.to_csv("scored_reviews.csv", index=False, encoding="utf-8")
print(df.queue.value_counts().to_string())
print(f"{len(df)} reviews in {time.time()-t0:.1f}s ({len(df)/(time.time()-t0):.0f} reviews/s)")
