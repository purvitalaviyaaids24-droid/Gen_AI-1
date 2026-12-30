"""Prompt Lab.  Run:  streamlit run app.py"""
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from llm_utils import MODEL_ID, TECHNIQUES, build_prompt, classify, generate

FEEDBACK_FILE = Path(__file__).resolve().parent / "feedback.csv"
COLUMNS = ["time", "rater", "tab", "technique", "input", "output", "rating", "comment"]
STYLES = {
    "plain": "{p}",
    "role": "You are a helpful expert teacher.\n\n{p}",
    "step-by-step": "{p}\n\nThink step by step, then give the final answer.",
    "structured": "{p}\n\nAnswer as short bullet points.",
}


def load_feedback():
    if FEEDBACK_FILE.exists():
        return pd.read_csv(FEEDBACK_FILE)
    return pd.DataFrame(columns=COLUMNS)


def feedback_form(key):
    """Show the last answer of a tab and save a rating for it."""
    last = st.session_state.get(key)
    if not last:
        return
    st.markdown("**Answer**")
    st.write(last["output"] or "(empty answer)")
    st.caption(f"Time {last['latency']} s | input tokens {last['input_tokens']} "
               f"| output tokens {last['output_tokens']}")
    if last.get("saved"):
        st.success("Rating saved.")
        return
    with st.form(key + "_form"):
        rater = st.selectbox("Rater", ["me", "classmate 1", "classmate 2"])
        rating = st.radio("Rating", ["👍 good", "👎 bad"], horizontal=True)
        comment = st.text_input("Comment (no personal data)")
        if st.form_submit_button("Save rating"):
            row = {"time": datetime.now().isoformat(timespec="seconds"), "rater": rater,
                   "tab": key, "technique": last["technique"], "input": last["input"],
                   "output": last["output"],
                   "rating": 1 if rating.startswith("👍") else 0, "comment": comment}
            pd.DataFrame([row], columns=COLUMNS).to_csv(
                FEEDBACK_FILE, mode="a", index=False, header=not FEEDBACK_FILE.exists())
            last["saved"] = True
            st.rerun()


def run_and_store(key, technique, user_input, function):
    """Call Gemini, show friendly errors, and remember the answer."""
    try:
        with st.spinner("Asking Gemini..."):
            result = function()
    except (ValueError, RuntimeError) as e:
        st.error(str(e))
        return
    if result["error"]:
        st.error(result["error"])
        return
    st.session_state[key] = dict(result, technique=technique, input=user_input,
                                 output=result.get("label") or result["text"])


st.set_page_config(page_title="Prompt Lab")
st.title("Prompt Lab")
playground, classifier, dashboard, about = st.tabs(
    ["Playground", "Tweet Classifier", "Feedback Dashboard", "About"])

with playground:
    style = st.selectbox("Technique", list(STYLES))
    prompt = st.text_area("Prompt", "Explain overfitting in two sentences.")
    temperature = st.slider("Temperature", 0.0, 2.0, 1.0, 0.1)
    top_p = st.slider("Top-P", 0.05, 1.0, 0.95, 0.05)
    top_k = st.slider("Top-K", 1, 100, 40)
    max_tokens = st.slider("Max output tokens", 50, 2000, 500, 50)
    st.caption("Newer Gemini models may ignore or reject temperature, top-P and top-K.")
    if st.button("Generate"):
        if not prompt.strip():
            st.warning("Type a prompt first.")
        else:
            run_and_store("playground", style, prompt, lambda: generate(
                STYLES[style].format(p=prompt), temperature=temperature, top_p=top_p,
                top_k=top_k, max_tokens=max_tokens, use_cache=False))
    feedback_form("playground")

with classifier:
    technique = st.selectbox("Prompt technique", TECHNIQUES)
    tweet = st.text_area("Tweet", "My flight got cancelled and no one is helping.")
    with st.expander("See the prompt"):
        st.code(build_prompt(tweet, technique), language="text")
    if st.button("Classify"):
        if not tweet.strip():
            st.warning("Type a tweet first.")
        else:
            run_and_store("classifier", technique, tweet,
                          lambda: classify(tweet, technique, use_cache=False))
    feedback_form("classifier")

with dashboard:
    data = load_feedback()
    if data.empty:
        st.info("No ratings yet. Rate an answer in another tab.")
    else:
        st.metric("Total ratings", len(data))
        summary = data.groupby(["tab", "technique"])["rating"].agg(["count", "mean"])
        summary = summary.rename(columns={"mean": "positive_rate"}).reset_index()
        st.dataframe(summary)
        st.bar_chart(data.groupby("technique")["rating"].mean())
        st.dataframe(data)
        st.download_button("Download CSV", data.to_csv(index=False),
                           "feedback.csv", "text/csv")

with about:
    st.write(f"Prompt Lab uses the Gemini model `{MODEL_ID}` to try prompting "
             "techniques and collect feedback. Do not enter personal data: "
             "free-tier content may be used by Google.")
