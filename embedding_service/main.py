from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer, CrossEncoder

# 1. Create the FastAPI application
app = FastAPI(title="Hybrid RAG Embedding & Reranker Service")

# 2. Load the two Hugging Face models into memory ONCE when the server starts
# Diagram box: FastAPI -> BAAI/bge-small-en-v1.5 (Dense Vector)
print("Loading embedding model: BAAI/bge-small-en-v1.5 ...")
embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# Diagram box: Reranking -> FastAPI -> BAAI/bge-reranker-base
print("Loading reranker model: BAAI/bge-reranker-base ...")
rerank_model = CrossEncoder("BAAI/bge-reranker-base")
print("Both models loaded and ready!")


# --- Request/Response Schemas (like Laravel FormRequest validation) ---

class EmbedRequest(BaseModel):
    texts: List[str]


class RerankItem(BaseModel):
    text: str
    metadata: Dict[str, Any] = {}


class RerankRequest(BaseModel):
    query: str
    chunks: List[RerankItem]
    top_k: int = 3


# --- Endpoint 1: Health Check ---
@app.get("/")
def health_check():
    return {"status": "ok", "service": "embedding_and_reranker"}


# --- Endpoint 2: Dense Embeddings (BAAI/bge-small-en-v1.5) ---
@app.post("/embed")
def create_embeddings(request: EmbedRequest):
    """
    Takes a list of texts (PDF chunks or a user query)
    and returns Dense Vectors (lists of numbers representing meaning).
    """
    # normalize_embeddings=True makes vectors ideal for Cosine Similarity in Qdrant
    vectors = embed_model.encode(request.texts, normalize_embeddings=True)
    return {"embeddings": vectors.tolist()}


# --- Endpoint 3: Reranking (BAAI/bge-reranker-base) ---
@app.post("/rerank")
def rerank_chunks(request: RerankRequest):
    """
    Takes a user Query + candidate chunks (Top k x 2 & Adjacent Chunks),
    scores each (query, chunk) pair, and returns only the best Top k Chunks.
    """
    if not request.chunks:
        return {"results": []}

    # CrossEncoder expects pairs of: [(query, chunk_1), (query, chunk_2), ...]
    pairs = [(request.query, item.text) for item in request.chunks]
    scores = rerank_model.predict(pairs)

    # Combine each chunk with its new reranker score
    ranked = []
    for item, score in zip(request.chunks, scores):
        ranked.append({
            "text": item.text,
            "metadata": item.metadata,
            "score": float(score),
        })

    # Sort highest score first and keep only Top k
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return {"results": ranked[: request.top_k]}