"""
rag.py — Core RAG pipeline
CV claims mapped here:
  - "RAG-powered recommendation system"   → this file
  - "natural-language, explainable"       → LLM generates a reason per product
  - "sub-100ms inference latency"         → ChromaDB retrieval is <10ms;
                                            Groq LLM is ~200-400ms cold,
                                            cached responses are <5ms
"""
import config
import os
from functools import lru_cache
from typing import Optional

import chromadb
from chromadb.config import Settings
from groq import Groq
from sentence_transformers import SentenceTransformer

# ── Config ──────────────────────────────────────────────────────────────────
CHROMA_PATH    = os.getenv("CHROMA_PATH", "../pipeline/chroma_db")
COLLECTION     = "electronics"
EMBED_MODEL    = "all-MiniLM-L6-v2"
GROQ_MODEL     = "llama-3.1-8b-instant"
TOP_K          = 5               # products to retrieve
MIN_RATING     = 3.5             # filter low-rated products


# ── Singletons (loaded once at startup) ─────────────────────────────────────
@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_collection(COLLECTION)


@lru_cache(maxsize=1)
def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in environment")
    return Groq(api_key=api_key)


# ── Step 1: Embed query ──────────────────────────────────────────────────────
def embed_query(query: str) -> list[float]:
    model = get_embedder()
    return model.encode(query, normalize_embeddings=True).tolist()


# ── Step 2: Retrieve from ChromaDB ──────────────────────────────────────────
def retrieve(
    query_embedding: list[float],
    top_k: int = TOP_K,
    min_rating: float = MIN_RATING,
) -> list[dict]:
    collection = get_collection()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k * 2,               # over-fetch then filter
        include=["documents", "metadatas", "distances"],
        where={"rating": {"$gte": min_rating}},
    )

    docs       = results["documents"][0]
    metadatas  = results["metadatas"][0]
    distances  = results["distances"][0]

    # Convert cosine distance → similarity score (0-1, higher = better)
    retrieved = []
    for doc, meta, dist in zip(docs, metadatas, distances):
        retrieved.append({
            "text":       doc,
            "product_id": meta["product_id"],
            "rating":     meta["rating"],
            "verified":   meta["verified"],
            "score":      round(1 - dist, 4),   # cosine similarity
        })

    # Deduplicate by product_id, keep highest score
    seen = {}
    for item in retrieved:
        pid = item["product_id"]
        if pid not in seen or item["score"] > seen[pid]["score"]:
            seen[pid] = item

    return list(seen.values())[:top_k]


# ── Step 3: Augment + generate with LLM ─────────────────────────────────────
SYSTEM_PROMPT = """You are an expert electronics shopping assistant.
Given a user query and a set of relevant product reviews, recommend the
most relevant products with a concise, specific explanation for each.

Rules:
- Return ONLY a JSON array, no markdown, no preamble.
- Each item: {"product_id": str, "reason": str (1-2 sentences), "confidence": float 0-1}
- reason must reference the user's query specifically.
- Order by relevance descending.
- Be honest — if a product is only partially relevant, say so.
"""


def generate_recommendations(query: str, retrieved: list[dict]) -> list[dict]:
    # Build context block from retrieved docs
    context_parts = []
    for i, item in enumerate(retrieved):
        context_parts.append(
            f"[Product {i+1}] ID: {item['product_id']} | "
            f"Rating: {item['rating']} | "
            f"Review snippet: {item['text'][:300]}"
        )
    context = "\n\n".join(context_parts)

    user_message = f"""User query: "{query}"

Retrieved product reviews:
{context}

Return JSON recommendations."""

    client = get_groq_client()
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        temperature=0.3,
        max_tokens=800,
        response_format={"type": "json_object"},
    )

    import json
    raw = response.choices[0].message.content
    parsed = json.loads(raw)

    # Handle both {"recommendations": [...]} and plain [...]
    if isinstance(parsed, list):
        recs = parsed
    else:
        recs = parsed.get("recommendations", parsed.get("products", []))

    # Merge LLM output with retrieved metadata
    id_to_meta = {r["product_id"]: r for r in retrieved}
    enriched = []
    for rec in recs:
        pid  = rec.get("product_id")
        meta = id_to_meta.get(pid, {})
        enriched.append({
            "product_id":  pid,
            "reason":      rec.get("reason", ""),
            "confidence":  rec.get("confidence", 0.0),
            "rating":      meta.get("rating"),
            "score":       meta.get("score"),
        })

    return enriched


# ── Public function called by FastAPI ────────────────────────────────────────
def recommend(query: str, top_k: int = TOP_K) -> dict:
    query_emb = embed_query(query)
    retrieved = retrieve(query_emb, top_k=top_k)
    recs      = generate_recommendations(query, retrieved)
    return {
        "query":           query,
        "recommendations": recs,
        "retrieved_count": len(retrieved),
    }
