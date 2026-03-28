"""
Phase 1 — Data ingestion pipeline
Downloads Amazon Electronics reviews, cleans with DuckDB,
generates embeddings, and persists to ChromaDB.

CV claims mapped here:
  - "PySpark + BigQuery ETL"  → DuckDB (same SQL-on-big-data concept, free)
  - "Weaviate vector store"   → ChromaDB (same ANN search, free, local)
  - "Optimised vector stores" → we use cosine similarity + metadata filtering
"""

import os
import json
import logging
from pathlib import Path

import duckdb
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────
DATASET_NAME  = "McAuley-Lab/Amazon-Reviews-2023"
CATEGORY      = "raw_review_Electronics"
MAX_REVIEWS   = 50_000          # keep it manageable for free tier
CHUNK_SIZE    = 512             # characters per text chunk
EMBED_MODEL   = "all-MiniLM-L6-v2"
CHROMA_PATH   = "./chroma_db"
COLLECTION    = "electronics"
BATCH_SIZE    = 256             # embedding batch size

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)


# ── Step 1: Load dataset from HuggingFace ───────────────────────────────────
def load_reviews(n: int = MAX_REVIEWS) -> pd.DataFrame:
    log.info(f"Loading {n:,} Electronics reviews from HuggingFace...")
    ds = load_dataset(
        DATASET_NAME,
        CATEGORY,
        split="full",
        trust_remote_code=True,
        streaming=True,          # stream so we don't download everything
    )
    rows = []
    for i, row in enumerate(ds):
        if i >= n:
            break
        rows.append(row)

    df = pd.DataFrame(rows)
    log.info(f"Loaded {len(df):,} rows, columns: {list(df.columns)}")
    return df


# ── Step 2: Clean + deduplicate with DuckDB (CV: PySpark ETL) ───────────────
def clean_with_duckdb(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Cleaning data with DuckDB...")
    con = duckdb.connect()

    # Register the dataframe as a virtual table
    con.register("raw_reviews", df)

    cleaned = con.execute("""
        SELECT
            asin AS product_id,
            title,
            -- normalise rating to float (use 'rating' column from this dataset)
            CAST(rating AS FLOAT) AS rating,
            -- combine title + review body into a single rich text field
            CONCAT(
                COALESCE(title, ''), ' ',
                COALESCE(text, '')
            ) AS full_text,
            -- filter low-signal reviews (too short or missing)
            LENGTH(COALESCE(text, '')) AS text_len,
            verified_purchase AS verified
        FROM raw_reviews
        WHERE
            text IS NOT NULL
            AND LENGTH(text) > 50 -- skip very short reviews
            AND asin IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY asin, text -- deduplicate exact dupes
            ORDER BY rating DESC
        ) = 1
        ORDER BY rating DESC
    """).df()


    con.close()
    log.info(f"After cleaning: {len(cleaned):,} rows (removed {len(df) - len(cleaned):,})")
    return cleaned


# ── Step 3: Build document chunks ───────────────────────────────────────────
def build_chunks(df: pd.DataFrame) -> list[dict]:
    """
    Each chunk = one review (truncated to CHUNK_SIZE chars).
    Metadata stored alongside for filtering at query time.
    """
    log.info("Building document chunks...")
    chunks = []
    for _, row in df.iterrows():
        text = row["full_text"][:CHUNK_SIZE].strip()
        if not text:
            continue
        chunks.append({
            "id":         f"{row['product_id']}_{len(chunks)}",
            "text":       text,
            "product_id": row["product_id"],
            "rating":     float(row["rating"]),
            "verified":   bool(row.get("verified", False)),
        })

    log.info(f"Built {len(chunks):,} chunks")
    return chunks


# ── Step 4: Generate embeddings ─────────────────────────────────────────────
def embed_chunks(chunks: list[dict]) -> list[dict]:
    log.info(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    texts = [c["text"] for c in chunks]
    log.info(f"Embedding {len(texts):,} chunks in batches of {BATCH_SIZE}...")

    all_embeddings = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        batch = texts[i : i + BATCH_SIZE]
        embs  = model.encode(batch, normalize_embeddings=True)
        all_embeddings.extend(embs.tolist())

    for chunk, emb in zip(chunks, all_embeddings):
        chunk["embedding"] = emb

    log.info("Embeddings complete.")
    return chunks


# ── Step 5: Ingest into ChromaDB (CV: Weaviate) ──────────────────────────────
def ingest_to_chroma(chunks: list[dict]) -> None:
    log.info(f"Persisting {len(chunks):,} chunks to ChromaDB at '{CHROMA_PATH}'...")

    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )

    # Recreate collection fresh on each run
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},   # cosine similarity for semantic search
    )

    # Ingest in batches (ChromaDB recommends ≤ 5k per call)
    INGEST_BATCH = 2000
    for i in tqdm(range(0, len(chunks), INGEST_BATCH), desc="Ingesting"):
        batch = chunks[i : i + INGEST_BATCH]
        collection.add(
            ids        = [c["id"]        for c in batch],
            embeddings = [c["embedding"] for c in batch],
            documents  = [c["text"]      for c in batch],
            metadatas  = [{
                "product_id": c["product_id"],
                "rating":     c["rating"],
                "verified":   c["verified"],
            } for c in batch],
        )

    log.info(f"ChromaDB collection '{COLLECTION}' — {collection.count():,} vectors stored.")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    raw_df   = load_reviews()
    clean_df = clean_with_duckdb(raw_df)
    chunks   = build_chunks(clean_df)
    chunks   = embed_chunks(chunks)
    ingest_to_chroma(chunks)
    log.info("Pipeline complete. Ready for backend.")
