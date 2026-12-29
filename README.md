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

## Evaluation
`evaluation/run_eval.py` asks 20 questions with known answers, using three small made-up documents in `data/docs/`.

Result on December 29, 2026, with `llama3.1:8b`:

| Test | Score |
|---|---|
| Finding facts | 7/8 |
| Math questions | 8/8 |
| Saying "I don't know" when the answer is not there | 3/4 |
| **Total** | **18/20** |

The two misses:
- **"On which day is the irrigation system checked?"** The search did not return the right document, so the model said it did not know.
- **"Who owns the farm?"** The model correctly said the documents do not mention it, but the scoring only accepts the words "I don't know".

This is a small test on simple documents, so results on other files may differ. To run it:
```
python ingest.py
python evaluation/run_eval.py
```
