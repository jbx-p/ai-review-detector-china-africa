"""streamlit run app.py -- --model-dir model_dir      Demo a platform could actually use: score, flag, route to review."""
import sys, argparse, pandas as pd, streamlit as st
from review_detector import AIReviewDetector
ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", default="model_dir")
args, _ = ap.parse_known_args(sys.argv[1:])

@st.cache_resource
def load(): return AIReviewDetector(args.model_dir)
det = load()
st.title("AI-generated review screening")
tau = st.sidebar.slider("Flag for human review when P(AI) is at least", 0.50, 0.99, det.threshold, 0.01)
st.sidebar.caption("Lower = catches more AI reviews but wrongly flags more genuine ones. "
                   "Set it from the cost of each error, not from accuracy alone.")
tab1, tab2 = st.tabs(["One review", "CSV of reviews"])
with tab1:
    t = st.text_area("Paste a review", height=140)
    if st.button("Score") and t.strip():
        p = det.predict_proba([t])[0]
        st.metric("P(AI-generated)", f"{p:.1%}")
        st.write("FLAG for review" if p >= tau else "Pass (treated as human-written)")
with tab2:
    f = st.file_uploader("CSV with a 'text' column", type="csv")
    if f:
        df = pd.read_csv(f); df["p_ai"] = det.predict_proba(df["text"].astype(str).tolist())
        df["flag"] = df["p_ai"] >= tau
        st.write(f"{int(df['flag'].sum())} of {len(df)} reviews flagged")
        st.dataframe(df.sort_values("p_ai", ascending=False))
        st.download_button("Download scored CSV", df.to_csv(index=False), "scored_reviews.csv")
