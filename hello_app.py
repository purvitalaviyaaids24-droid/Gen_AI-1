"""Task 1: first Streamlit app.  Run:  streamlit run hello_app.py"""
import streamlit as st

from llm_utils import generate

st.title("Hello Gemini")

if "count" not in st.session_state:
    st.session_state.count = 0
    st.session_state.answer = ""

prompt = st.text_input("Ask something", "Say hello in one sentence.")
if st.button("Send") and prompt.strip():
    try:
        result = generate(prompt, use_cache=False)
        st.session_state.answer = result["error"] or result["text"]
        st.session_state.count += 1
    except (ValueError, RuntimeError) as e:
        st.error(str(e))

st.write(st.session_state.answer)
st.caption(f"Calls in this session: {st.session_state.count}")
