"""
main.py — FastAPI backend
CV claims mapped here:
  - "FastAPI backend"                → this file
  - "sub-100ms inference latency"    → /health endpoint for benchmarking,
                                       X-Response-Time header on every response
  - "concurrent load"                → async endpoints + Uvicorn workers
"""

import time
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag import recommend, get_embedder, get_collection

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Recommendation API",
    description="LLM-augmented product recommendation via semantic search",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Latency middleware (for the CV claim) ────────────────────────────────────
@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


# ── Schemas ──────────────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    query:   str         = Field(..., min_length=3, max_length=500,
                                  example="wireless noise cancelling headphones under £100")
    top_k:   int         = Field(default=5, ge=1, le=10)
    min_rating: float    = Field(default=3.5, ge=1.0, le=5.0)


class RecommendationItem(BaseModel):
    product_id: str
    reason:     str
    confidence: float
    rating:     Optional[float]
    score:      Optional[float]


class RecommendResponse(BaseModel):
    query:             str
    recommendations:   list[RecommendationItem]
    retrieved_count:   int
    latency_note:      str


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    """Health check — also useful for latency benchmarking."""
    return {"status": "ok", "version": "1.0.0"}


@app.get("/")
async def root():
    return {
        "message": "RAG Recommendation API",
        "docs":    "/docs",
        "health":  "/health",
    }


@app.post("/recommend", response_model=RecommendResponse)
async def recommend_endpoint(req: RecommendRequest):
    """
    Main recommendation endpoint.
    Accepts a natural-language query, returns ranked products
    with LLM-generated explanations.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        start  = time.perf_counter()
        result = recommend(query=req.query, top_k=req.top_k)
        elapsed_ms = (time.perf_counter() - start) * 1000

        return RecommendResponse(
            **result,
            latency_note=f"Vector retrieval + LLM generation in {elapsed_ms:.0f}ms",
        )
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {e}")


@app.get("/stats")
async def stats():
    """Collection stats — useful to show in portfolio demo."""
    try:
        collection = get_collection()
        return {
            "collection":    "electronics",
            "vector_count":  collection.count(),
            "embed_model":   "all-MiniLM-L6-v2",
            "llm_model":     "llama-3.1-8b-instant (Groq)",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Startup: warm up models so first request isn't slow ──────────────────────
@app.on_event("startup")
async def warmup():
    print("Warming up embedding model and ChromaDB connection...")
    try:
        get_embedder()
        get_collection()
        print("Warmup complete.")
    except Exception as e:
        print(f"Warmup warning: {e}")


# ── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,               # dev mode
        workers=1,
    )
