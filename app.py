"""Streamlit UI for the Python RAG Assistant."""
import os
import streamlit as st
from rag.agent import agent

st.set_page_config(page_title="Python RAG Assistant", page_icon="🐍", layout="centered")

st.title("🐍 Python RAG Assistant")
st.caption("Ask Python questions — answers come strictly from a curated corpus.")

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Your question:", placeholder="How do I merge two dictionaries?")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Thinking..."):
        result = agent.invoke({
            "question": question,
            "chunks": [],
            "grade": "",
            "retry_count": 0,
            "answer": "",
        })

    st.session_state.history.append({
        "question": question,
        "answer": result["answer"],
        "sources": result.get("chunks", []),
        "grade": result.get("grade", ""),
    })

# Render history
for entry in reversed(st.session_state.history):
    st.markdown(f"*Q:* {entry['question']}")
    st.markdown(f"*A:* {entry['answer']}")
    if entry["sources"]:
        with st.expander("📚 Sources"):
            for i, src in enumerate(entry["sources"], 1):
                st.markdown(f"*[{i}] Source ID: {src['id']}* — {src.get('topic','')}")
                st.code(src["text"][:500])
    st.divider()