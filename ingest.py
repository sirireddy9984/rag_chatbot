from pathlib import Path
import json
from typing import List, Dict
from tqdm import tqdm
from pypdf import PdfReader

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("data/docs")
DB_DIR = Path("db")
DB_DIR.mkdir(exist_ok=True)

INDEX_PATH = DB_DIR / "faiss.index"
META_PATH = DB_DIR / "chunks.json"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBED_MODEL_NAME)


def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 150) -> List[str]:
    text = " ".join(text.split())
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i:i + chunk_size])
        i += (chunk_size - overlap)
    return chunks


def load_documents() -> List[Dict]:
    docs = []
    for file in DOCS_DIR.glob("*"):
        ext = file.suffix.lower()
        if ext == ".txt":
            docs.append({"source": file.name, "text": read_txt(file)})
        elif ext == ".pdf":
            docs.append({"source": file.name, "text": read_pdf(file)})
    return docs


def main():
    docs = load_documents()
    if not docs:
        print("❌ No documents found. Put PDF/TXT files in data/docs/")
        return

    chunks = []
    metas = []

    for d in docs:
        chs = chunk_text(d["text"])
        for i, ch in enumerate(chs):
            chunks.append(ch)
            metas.append({"source": d["source"], "chunk": i})

    print(f"✅ Total chunks: {len(chunks)}")

    # Embed in batches
    vectors = []
    batch = 64
    for i in tqdm(range(0, len(chunks), batch), desc="Embedding"):
        emb = embedder.encode(chunks[i:i+batch], normalize_embeddings=True)
        vectors.append(emb)

    vectors = np.vstack(vectors).astype("float32")

    # Build FAISS index
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product works like cosine because vectors are normalized
    index.add(vectors)

    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps({"metas": metas, "chunks": chunks}, ensure_ascii=False), encoding="utf-8")

    print(f"✅ Saved index to {INDEX_PATH}")
    print(f"✅ Saved chunks to {META_PATH}")


if __name__ == "__main__":
    main()
