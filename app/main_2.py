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

from langchain_community.vectorstores.faiss import FAISS
from langchain_classic.schema.document import Document
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.embeddings import SentenceTransformerEmbeddings  # or SentenceTransformerEmbeddings
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_ollama import OllamaLLM

# -------------------- Config --------------------
DATA_DIR = "./data_store"
INDEX_FILE = os.path.join(DATA_DIR, "faiss.index")
META_FILE = os.path.join(DATA_DIR, "meta.pkl")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
OLLAMA_MODEL = "gemma3:1b"
TOP_K = 2

os.makedirs(DATA_DIR, exist_ok=True)

app_2 = FastAPI(title="RAG + LangChain + Ollama (Gemma3:1b)")

embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
index: faiss.IndexFlatIP = None
metadata: List[dict] = []

llm = OllamaLLM(model=OLLAMA_MODEL, temperature=0)

class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K

# -------------------- FAISS Index --------------------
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

    # Save index and metadata
    faiss.write_index(idx, INDEX_FILE)
    with open(META_FILE, "wb") as f:
        pickle.dump(metadata, f)

    index = idx
    return idx, metadata

def load_index() -> bool:
    """Load FAISS index and metadata from disk."""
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
    build_index_from_texts(texts)
    return {"status": "ingested", "n_docs": len(texts)}

@app_2.post("/ingest")
async def ingest():
    try:
        result = ingest_csv()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def get_langchain_retriever():
    """Wrap FAISS index + metadata into a LangChain retriever."""
    global index, metadata
    if index is None or not metadata:
        raise ValueError("Index not built yet.")

    docs = [Document(page_content=t["text"]) for t in metadata]

    docstore = InMemoryDocstore({str(i): doc for i, doc in enumerate(docs)})

    index_to_docstore_id = {i: str(i) for i in range(len(docs))}

    embedding_func = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectorstore = FAISS(
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
        embedding_function=embedding_func
    )

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})
    return retriever

def query_with_langchain(question: str):
    retriever = get_langchain_retriever()
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    result = qa_chain({"query": question})
    return {
        "answer": result["result"],
        "retrieved": [doc.page_content for doc in result["source_documents"]]
    }

@app_2.post("/api/ask")
async def query_q(req: QueryRequest):
    try:
        return query_with_langchain(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app_2.get("/status")
async def status():
    return {"index_built": index is not None, "n_docs": len(metadata) if metadata else 0}