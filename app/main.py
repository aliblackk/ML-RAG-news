# fastapi_rag_ollama_gemma3.py
# FastAPI app implementing a simple RAG pipeline + local Ollama (Gemma3:1b) backend.
# Features:
# - Ingest `data.csv` (expects a 'full_content' column) to build FAISS index with sentence-transformers embeddings
# - /ingest endpoint to (re)build index
# - /query endpoint to retrieve relevant docs and call Ollama local API to answer questions
# - Saves FAISS index and metadata to disk for reuse

from fastapi import FastAPI, UploadFile, File, HTTPException
from ollama import chat
from pydantic import BaseModel
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle
import requests
from typing import List

DATA_DIR = "./data_store"
INDEX_FILE = os.path.join(DATA_DIR, "faiss.index")
META_FILE = os.path.join(DATA_DIR, "meta.pkl")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  
EMBED_DIM = 384  # dimensionality for all-MiniLM-L6-v2
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "gemma3:1b"  
TOP_K = 5

app = FastAPI(title="RAG + Ollama (Gemma3:1b) Example")

os.makedirs(DATA_DIR, exist_ok=True)

embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
index = None
metadata = [] 


def build_index_from_texts(texts: List[str]):
    global index, metadata
    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    n, d = embeddings.shape
    assert d == EMBED_DIM, f"Embedding dim mismatch: got {d}, expected {EMBED_DIM}"

    idx = faiss.IndexFlatIP(d)  # use inner-product on normalized vectors (cosine)
    # normalize
    faiss.normalize_L2(embeddings)
    idx.add(embeddings)

    # build metadata list
    metadata = [{"text": t} for t in texts]

    faiss.write_index(idx, INDEX_FILE)
    with open(META_FILE, "wb") as f:
        pickle.dump(metadata, f)

    index = idx
    return idx, metadata


def load_index():
    global index, metadata
    if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
        idx = faiss.read_index(INDEX_FILE)
        with open(META_FILE, "rb") as f:
            metadata = pickle.load(f)
        index = idx
        return True
    return False


def retrieve(query: str, top_k: int = TOP_K):
    if index is None:
        raise ValueError("Index not built. Call /ingest first.")
    emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(emb)
    D, I = index.search(emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        results.append({"score": float(score), "text": metadata[idx]["text"], "id": int(idx)})
    return results


class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K

doc_embeddings = None
text = []
model = SentenceTransformer("all-MiniLM-L6-v2")

def ingest_csv():
    global doc_embeddings, texts
    df = pd.read_csv("data.csv")
    texts = df["full_content"][df["full_content"].notnull()].astype(str).tolist()[:2]
    doc_embeddings = model.encode(texts, convert_to_tensor=True)
    return {"status": "ingested", "n_docs": len(texts)}

ingest_csv()

def retrieve_local(question, top_k):
    global doc_embeddings, texts
    from sentence_transformers import util
    query_emb = model.encode(question, convert_to_tensor=True)

    scores = util.pytorch_cos_sim(query_emb, doc_embeddings)[0]
    best_doc_id = scores.argmax().item()
    sim_idx = scores.argsort().tolist()[::-1][:top_k]

    print("Query:", question)
    print(scores)
    print("Best match:", texts[best_doc_id])
    return [texts[i] for i in sim_idx]


@app.post("/api/ask")
async def query_q(req: QueryRequest):
    """Retrieve top-k docs and ask Ollama Gemma3:12b to answer using retrieved context."""
    retrieved = retrieve_local(req.question, req.top_k)

    messages = [
        {
            'role': 'system',
            'content': f"""
            You are an assistant that answers questions using ONLY the provided context.
            If the answer is not contained in the context, say you don't know. Provide short, factual answers and cite DOC numbers when quoting.
            INSTRUCTIONS: Answer the USER QUESTION using the CONTEXT. If you cite a fact, include the DOC number in brackets.
            CONTEXT:
            {" | ".join(retrieved)}
            """,
        },
        {
            'role': 'user',
            'content': req.question
        }
    ]

    response = chat(
        model=OLLAMA_MODEL,
        messages=messages,
        options={'temperature': 0}
    )

    return {"answer": response.message.content, "retrieved": retrieved}


@app.get("/status")
async def status():
    return {"index_built": index is not None, "n_docs": len(metadata) if metadata else 0}