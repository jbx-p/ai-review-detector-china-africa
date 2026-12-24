"""python benchmark.py model_dir reviews.csv   (CSV needs a 'text' column). Reports speed and size."""
import sys, time, os, pandas as pd
from review_detector import AIReviewDetector
model_dir, csv = sys.argv[1], sys.argv[2]
texts = pd.read_csv(csv)["text"].astype(str).tolist()
for prefer in (False, True):
    d = AIReviewDetector(model_dir, prefer_int8=prefer)
    d.predict(texts[:16])                               # warm-up
    t = time.perf_counter(); d.predict(texts); dt = time.perf_counter() - t
    mb = os.path.getsize(os.path.join(model_dir, d.model_file)) / 1e6
    print(f"{d.model_file:16s} {mb:7.1f} MB  {len(texts)/dt:7.1f} reviews/s  {1000*dt/len(texts):6.1f} ms/review")
