# RAG Chatbot (Ollama + FAISS + Streamlit)

A 100% free Retrieval-Augmented Generation (RAG) chatbot that answers questions using your own documents (PDF/TXT).
Runs locally using Ollama.

## Tech Stack
- Ollama (local LLM)
- SentenceTransformers embeddings
- FAISS vector search
- Streamlit UI
- PyPDF for PDF loading

## Tool Calling
The model can choose to use a calculator when a question needs math.

1. The app finds the most relevant document chunks.
2. The model gets the chunks, the question and a description of the calculator.
3. If it needs math, it asks for the calculator. `tools.py` runs it and sends the result back.
4. The model writes the final answer, and the app shows any tool it used.

The calculator accepts only numbers and `+ - * / ( )`. It does not use `eval()`, so it cannot run code.

## How to Run
```
pip install -r requirements.txt
ollama pull llama3.1:8b
python ingest.py
streamlit run app.py
```

Run the tests with `pip install pytest`, then `python -m pytest`.
