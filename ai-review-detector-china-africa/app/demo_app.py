"""Demo: type any review and see whether it looks AI-generated.
Run:  streamlit run demo_app.py -- --baseline-dir model_dir --adapted-dir model_dir_adapted --sample china_africa.csv
The adapted dir and the sample file are optional."""
import sys, os, re, html, argparse, datetime
import numpy as np, pandas as pd, streamlit as st
from review_detector import AIReviewDetector

ap = argparse.ArgumentParser()
ap.add_argument("--baseline-dir", default="model_dir")
ap.add_argument("--adapted-dir", default="model_dir_adapted")
ap.add_argument("--sample", default="china_africa.csv")
ap.add_argument("--feedback", default="feedback.csv")
args, _ = ap.parse_known_args(sys.argv[1:])
st.set_page_config(page_title="AI review checker", layout="wide")

@st.cache_resource
def load(path): return AIReviewDetector(path)
has_adapted = os.path.isdir(args.adapted_dir)
base = load(args.baseline_dir)
adapt = load(args.adapted_dir) if has_adapted else None

def queue(p, lo, hi): return "publish" if p < lo else ("human_review" if p < hi else "priority_check")
LABEL = {"publish": ("Looks human-written", "green"), "human_review": ("Possibly AI-generated: send to a moderator", "orange"),
         "priority_check": ("Very likely AI-generated: check first", "red")}

def word_influence(det, text, max_words=80):
    """Leave-one-word-out: how much does P(AI) change when a word is removed? (explains the model, not the truth)"""
    w = text.split()
    if len(w) < 2 or len(w) > max_words: return None
    variants = [" ".join(w[:i] + w[i + 1:]) for i in range(len(w))]
    p_full = float(det.predict_proba([text])[0]); p_var = det.predict_proba(variants)
    return w, p_full - np.asarray(p_var)

def render_words(w, infl):
    scale = max(0.02, float(np.max(np.abs(infl))))
    out = []
    for word, v in zip(w, infl):
        a = min(abs(v) / scale, 1.0) * 0.65
        col = f"rgba(214,69,65,{a:.2f})" if v > 0 else f"rgba(52,120,200,{a:.2f})"
        out.append(f'<span style="background:{col};padding:1px 3px;border-radius:3px">{html.escape(word)}</span>')
    return " ".join(out)

def reliability_notes(t):
    n = len(t.split()); notes = []
    if n < 5: notes.append("Very short (under 5 words). The model is unreliable on text this short.")
    letters = [c for c in t if c.isalpha()]
    if letters and sum(ord(c) < 128 for c in letters) / len(letters) < 0.9:
        notes.append("Mostly non-English text. The model was trained and tested on English only.")
    if re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", t): notes.append("Contains emoji. Few training or test reviews had them.")
    if n > 200: notes.append("Long text. Only the first 256 tokens are read.")
    return notes

def save_feedback(text, label):
    row = pd.DataFrame([{"text": text, "label": label, "time": datetime.datetime.now().isoformat(timespec="seconds")}])
    row.to_csv(args.feedback, mode="a", header=not os.path.exists(args.feedback), index=False, encoding="utf-8")
    st.session_state["saved"] = f"Saved as '{label}' in {args.feedback}. These can be added to training later."

st.title("AI review checker")
st.caption("Type or paste any review. The detector estimates how likely it is to be AI-generated. It is a screening aid for a moderator, not a verdict.")

with st.sidebar:
    st.header("Settings")
    lo = st.slider("Send to moderator at P(AI) of", 0.10, 0.99, 0.50, 0.01)
    hi = st.slider("Priority check at P(AI) of", 0.50, 0.999, 0.99, 0.001)
    st.caption("Higher thresholds wrongly flag fewer genuine customers but miss more AI reviews.")
    if has_adapted:
        which = st.radio("Main model", ["Adapted (trained with local reviews)", "Baseline (benchmark only)"])
    else:
        which = "Baseline (benchmark only)"; st.info("No adapted model found, so only the baseline is available.")
det = adapt if which.startswith("Adapted") else base

tab1, tab2, tab3 = st.tabs(["Check a review", "Screen a batch", "Accuracy and limits"])

with tab1:
    text = st.text_area("Review text", height=140, placeholder="Type or paste a review here, then press Check.")
    c1, c2 = st.columns([1, 4])
    if c1.button("Check review", type="primary") and text.strip():
        t = text.strip()
        res = {"text": t, "models": {}}
        for name, m in [("Baseline (benchmark only)", base)] + ([("Adapted (local reviews)", adapt)] if has_adapted else []):
            res["models"][name] = float(m.predict_proba([t])[0])
        res["infl"] = word_influence(det, t); res["notes"] = reliability_notes(t); res["main"] = float(det.predict_proba([t])[0])
        st.session_state["last"] = res; st.session_state.pop("saved", None)
        st.session_state.setdefault("history", []).insert(0, {"review": t[:90], "P(AI)": round(res["main"], 3), "model": which.split(" ")[0]})
    r = st.session_state.get("last")
    if r:
        q = queue(r["main"], lo, hi); lab, colour = LABEL[q]
        st.markdown(f"### :{colour}[{lab}]")
        st.progress(min(max(r["main"], 0.0), 1.0), text=f"P(AI-generated) = {r['main']:.1%}  ({which.split(' ')[0]} model)")
        for n in r["notes"]: st.warning(n)
        cols = st.columns(len(r["models"]))
        for c, (name, p) in zip(cols, r["models"].items()): c.metric(name, f"{p:.1%}")
        if has_adapted:
            a, b = r["models"]["Baseline (benchmark only)"], r["models"]["Adapted (local reviews)"]
            if (a >= 0.5) != (b >= 0.5): st.info("The two models disagree on this review. The baseline was trained on older AI text only.")
        if r["infl"]:
            w, infl = r["infl"]
            st.markdown("**Words that moved the score** (red pushes toward AI, blue toward human; computed by removing each word in turn)")
            st.markdown(render_words(w, infl), unsafe_allow_html=True)
            st.caption("This explains the model's behaviour, not whether the review is truly AI-written.")
        st.markdown("**Is the model wrong about this one?** Your answer is saved to a file that can be used to retrain it.")
        f1, f2, _ = st.columns([1, 1, 4])
        f1.button("It is human-written", on_click=save_feedback, args=(r["text"], "human"))
        f2.button("It is AI-written", on_click=save_feedback, args=(r["text"], "ai"))
        if st.session_state.get("saved"): st.success(st.session_state["saved"])
    if st.session_state.get("history"):
        with st.expander("Reviews checked in this session"):
            st.dataframe(pd.DataFrame(st.session_state["history"]), width="stretch")

with tab2:
    up = st.file_uploader("CSV with a 'text' column", type="csv")
    if os.path.exists(args.sample) and st.button("Use the built-in sample (300 reviews)"):
        st.session_state["df"] = pd.read_csv(args.sample)
    if up: st.session_state["df"] = pd.read_csv(up)
    df = st.session_state.get("df")
    if df is not None:
        df = df.copy(); df["p_ai"] = det.predict_proba(df["text"].astype(str).tolist())
        df["queue"] = [queue(p, lo, hi) for p in df.p_ai]
        c = df.queue.value_counts()
        m1, m2, m3 = st.columns(3)
        m1.metric("Publish", int(c.get("publish", 0))); m2.metric("Send to moderator", int(c.get("human_review", 0))); m3.metric("Priority check", int(c.get("priority_check", 0)))
        if "label" in df.columns:
            ai = df[df.label == "ai"]; hu = df[df.label == "human"]
            st.write(f"Labelled sample: {(ai.queue != 'publish').mean():.1%} of AI reviews sent for checking, {(hu.queue != 'publish').mean():.1%} of real reviews wrongly sent.")
        st.bar_chart(df.p_ai.round(1).value_counts().sort_index().rename("reviews"))
        st.dataframe(df.sort_values("p_ai", ascending=False), width="stretch")
        st.download_button("Download scored CSV", df.to_csv(index=False), "scored_reviews.csv")

with tab3:
    st.subheader("Measured on 150 real and 150 AI reviews (AliExpress, Jumia, Kilimall)")
    st.table(pd.DataFrame({"Baseline": ["50.3%", "9.3%", "91.3%"], "Adapted (5-fold cross-validation)": ["80.0%", "84.7%", "75.3%"]},
                          index=["Accuracy", "AI reviews detected", "Real reviews correctly passed"]))
    st.markdown("""
**What this tool can and cannot do**
- It can rank reviews by how much they resemble the AI reviews it was trained on, and it works best on English reviews of clothing, shoes and bags.
- It cannot prove that a review is AI-written. About one in four real reviews is wrongly flagged at the default threshold.
- AI reviews written in a style it has not seen, in other languages, or after heavy human editing may pass undetected.
- All AI reviews in the training and test pairs come from one language model, and the human labels are presumed, so the figures are not expected real-world accuracy.
- The feedback buttons build a file of corrected examples. Retraining on it is how accuracy on new styles would improve.""")
