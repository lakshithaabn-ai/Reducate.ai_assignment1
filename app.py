import time
import streamlit as st
from rag import Assistant

st.title("Offline Curriculum Assistant")
st.caption("Runs entirely on this laptop. Your data does not leave it.")


@st.cache_resource(show_spinner="Reading the document (first run only)...")
def load():
    return Assistant()


assistant = load()
mode = st.sidebar.radio("Retrieval", ["hybrid", "vector"])
question = st.text_input("Ask a question about the document")

if question:
    start = time.time()
    with st.spinner("Thinking..."):
        answer, passages = assistant.ask(question, mode)
    st.write(answer)
    st.caption(f"{time.time() - start:.1f} seconds")
    st.subheader("Passages used")
    for p in passages:
        with st.expander(f"Page {p['page']}"):
            st.write(p["text"])