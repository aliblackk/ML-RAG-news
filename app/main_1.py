# fastapi_rag_ollama_gemma3.py
# FastAPI app implementing RAG pipeline with FAISS + Ollama (Gemma3:1b)

from fastapi import FastAPI, HTTPException
from ollama import chat
from pydantic import BaseModel
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle
from typing import List

DATA_DIR = "./data_store"
INDEX_FILE = os.path.join(DATA_DIR, "faiss.index")
META_FILE = os.path.join(DATA_DIR, "meta.pkl")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  
EMBED_DIM = 384  
OLLAMA_MODEL = "gemma3:1b"  
TOP_K = 2

os.makedirs(DATA_DIR, exist_ok=True)

app_1 = FastAPI(title="RAG + Ollama (Gemma3:1b)")
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
index: faiss.IndexFlatIP = None
metadata: List[dict] = []

class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K

def build_index_from_texts(texts: List[str]):
    """Compute embeddings and build FAISS index."""
    global index, metadata
    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    n, d = embeddings.shape
    assert d == EMBED_DIM, f"Embedding dim mismatch: got {d}, expected {EMBED_DIM}"

    faiss.normalize_L2(embeddings)
    idx = faiss.IndexFlatIP(d)
    idx.add(embeddings)

    metadata = [{"text": t} for t in texts]

    faiss.write_index(idx, INDEX_FILE)
    with open(META_FILE, "wb") as f:
        pickle.dump(metadata, f)

    index = idx
    return idx, metadata

def load_index() -> bool:
    """Load FAISS index and metadata from disk if available."""
    global index, metadata
    if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
        idx = faiss.read_index(INDEX_FILE)
        with open(META_FILE, "rb") as f:
            metadata = pickle.load(f)
        index = idx
        return True
    return False

def ingest_csv(csv_path: str = "data.csv"):
    """Ingest CSV and build FAISS index."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found.")

    df = pd.read_csv(csv_path)
    if "full_content" not in df.columns:
        raise ValueError("CSV must contain a 'full_content' column.")

    texts = df["full_content"][df["full_content"].notnull()].astype(str).tolist()[:2]
    idx, meta = build_index_from_texts(texts)
    return {"status": "ingested", "n_docs": len(texts)}


def retrieve_local(query: str, top_k: int = TOP_K):
    """Retrieve top-k docs from FAISS index."""
    if index is None:
        raise ValueError("Index not built. Run /ingest first.")

    query_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_emb)
    D, I = index.search(query_emb, top_k)

    results = [
        {"text": metadata[i]["text"], "score": float(D[0][j]), "id": int(I[0][j])}
        for j, i in enumerate(I[0]) if i >= 0
    ]
    return results

@app_1.post("/ingest")
async def ingest():
    """Endpoint to ingest CSV and build FAISS index."""
    try:
        result = ingest_csv()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app_1.post("/api/ask")
async def query_q(req: QueryRequest):
    """Retrieve top-k docs and ask Ollama Gemma3:1b to answer."""
    try:
        retrieved_docs = retrieve_local(req.question, req.top_k)
        context_texts = [d["text"] for d in retrieved_docs]

        messages = [
            {
                "role": "system",
                "content": f"""
                You are an assistant that answers questions using ONLY the provided context.
                If the answer is not contained in the context, say you don't know.
                Provide short, factual answers and cite DOC numbers when quoting.
                CONTEXT:
                {" | ".join(context_texts)}
                """,
            },
            {
                "role": "user",
                "content": req.question
            }
        ]

        response = chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={"temperature": 0}
        )

        return {"answer": response.message.content, "retrieved": retrieved_docs}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app_1.get("/status")
async def status():
    return {"index_built": index is not None, "n_docs": len(metadata) if metadata else 0}