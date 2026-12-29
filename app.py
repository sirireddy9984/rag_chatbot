import sys
from pathlib import Path
import streamlit as st

# Helps imports if needed later; safe to keep
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag import retrieve, ask_with_tools

st.set_page_config(page_title="Free RAG Chatbot", layout="wide")
st.title("📚 Free RAG Chatbot (Ollama + FAISS)")

st.write("1) Put PDF/TXT files in `data/docs/`")
st.write("2) Run `python ingest.py`")
st.write("3) Run this app and ask questions")

k = st.slider("How many document chunks to use?", 1, 10, 4)
question = st.text_input("Ask a question:")

if st.button("Ask") and question.strip():
    try:
        results = retrieve(question, k=k)
    except Exception as e:
        st.error(str(e))
        st.stop()

    st.subheader("📌 Retrieved Context")
    contexts = []
    for r in results:
        contexts.append(r["text"])
        st.markdown(f"**Source:** {r['meta']['source']} | **Chunk:** {r['meta']['chunk']}")
        st.write(r["text"])
        st.divider()

    st.subheader("✅ Answer")
    try:
        result = ask_with_tools(question, contexts)
        st.write(result["answer"])
        for step in result["steps"]:
            st.info(f"🔧 Used {step['tool']}: {step['arguments']} → {step['result']}")
    except Exception as e:
        st.error("Ollama error. Make sure Ollama is running and the model is pulled.")
        st.code(str(e))
