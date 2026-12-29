import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer

from tools import TOOL_DEFINITIONS, run_tool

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
        if idx < 0:  # FAISS returns -1 when there are fewer than k chunks
            continue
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


SYSTEM_PROMPT = """You answer questions using ONLY the document text you are given.
If the answer is not in the text, say: "I don't know based on the documents."
If the answer needs math, use the calculator tool. Never do math yourself.
Questions about names, places or facts need no math: answer them directly, without the tool."""

MAX_STEPS = 4  # stops the model from calling tools forever


def ask_with_tools(question: str, contexts: List[str]) -> Dict:
    """Answer a question, letting the model use tools when it needs them.

    The loop: ask the model -> if it asks for a tool, run it and send the
    result back -> repeat until the model gives a normal answer.
    """
    context_block = "\n\n---\n\n".join(contexts)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"DOCUMENT TEXT:\n{context_block}\n\nQUESTION:\n{question}"},
    ]
    steps = []  # every tool call, so the app can show what happened

    for _ in range(MAX_STEPS):
        r = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "tools": TOOL_DEFINITIONS,
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=300,
        )
        r.raise_for_status()
        message = r.json()["message"]
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            return {"answer": message["content"].strip(), "steps": steps}

        # Small models sometimes call the calculator with no numbers at all.
        # That means no math is needed, so answer the normal way instead.
        if not any(ch.isdigit() for ch in json.dumps([c["function"]["arguments"] for c in tool_calls])):
            return {"answer": ask_ollama(question, contexts), "steps": steps}

        messages.append(message)
        for call in tool_calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            result = run_tool(name, arguments)
            steps.append({"tool": name, "arguments": arguments, "result": result})
            messages.append({"role": "tool", "tool_name": name, "content": result})

    return {"answer": "I could not finish this answer. Try a simpler question.", "steps": steps}
