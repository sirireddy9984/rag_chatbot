import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer

DB_DIR = Path("db")
INDEX_PATH = DB_DIR / "faiss.index"
META_PATH = DB_DIR / "chunks.json"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.1:8b"

embedder = SentenceTransformer(EMBED_MODEL_NAME)


def load_store():
    if not INDEX_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("Missing db files. Run: python ingest.py")

    index = faiss.read_index(str(INDEX_PATH))
    data = json.loads(META_PATH.read_text(encoding="utf-8"))
    return index, data["chunks"], data["metas"]


def retrieve(query: str, k: int = 4) -> List[Dict]:
    index, chunks, metas = load_store()

    q = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, k)

    results = []
    for idx in ids[0]:
        results.append({
            "text": chunks[idx],
            "meta": metas[idx]
        })
    return results


def ask_ollama(question: str, contexts: List[str]) -> str:
    context_block = "\n\n---\n\n".join(contexts)

    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.
If the answer is not in the context, say: "I don't know based on the documents."

CONTEXT:
{context_block}

QUESTION:
{question}
""".strip()

    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )
    r.raise_for_status()
    return r.json()["response"].strip()
