"""Document ingestion: PDF/text parsing, chunking, Qdrant indexing, and BM25 persistence."""

from __future__ import annotations

import hashlib
import pickle
import re
from pathlib import Path
from typing import Iterable

import fitz  # PyMuPDF
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.config import get_settings


class DocumentChunk(BaseModel):
    """Represents an indexed text chunk with citation metadata."""

    chunk_id: str
    text: str
    source: str
    page: int = 1


_embedder: SentenceTransformer | None = None
_qdrant_client: QdrantClient | None = None


def get_embedder() -> SentenceTransformer:
    """Lazy-load and cache the dense embedding model."""
    global _embedder
    if _embedder is None:
        settings = get_settings()
        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def get_qdrant_client() -> QdrantClient:
    """Lazy-load and cache the local Qdrant client."""
    global _qdrant_client
    if _qdrant_client is None:
        settings = get_settings()
        Path(settings.qdrant_path).mkdir(parents=True, exist_ok=True)
        _qdrant_client = QdrantClient(path=settings.qdrant_path)
    return _qdrant_client


def tokenize(text: str) -> list[str]:
    """Simple alphanumeric tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into overlapping character-bounded chunks on whitespace boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start + chunk_size // 2:
                end = split_at
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def extract_chunks_from_file(file_path: Path) -> list[DocumentChunk]:
    """Extract DocumentChunks from a PDF, TXT, or Markdown file."""
    chunks: list[DocumentChunk] = []
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        with fitz.open(file_path) as doc:
            for page_idx, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                for i, piece in enumerate(chunk_text(page_text)):
                    cid = hashlib.md5(f"{file_path.name}:{page_idx}:{i}:{piece[:40]}".encode()).hexdigest()
                    chunks.append(
                        DocumentChunk(
                            chunk_id=cid,
                            text=piece,
                            source=file_path.name,
                            page=page_idx,
                        )
                    )
    elif suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        for i, piece in enumerate(chunk_text(content)):
            cid = hashlib.md5(f"{file_path.name}:1:{i}:{piece[:40]}".encode()).hexdigest()
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    text=piece,
                    source=file_path.name,
                    page=1,
                )
            )
    else:
        raise ValueError(f"Unsupported file type: {file_path.suffix}")

    return chunks


def _ensure_collection(client: QdrantClient, collection_name: str, vector_size: int) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def index_files(file_paths: Iterable[str | Path]) -> int:
    """Ingest files into Qdrant (dense) and rebuild/persist the BM25 sparse index."""
    settings = get_settings()
    all_new_chunks: list[DocumentChunk] = []
    for fp in file_paths:
        all_new_chunks.extend(extract_chunks_from_file(Path(fp)))

    if not all_new_chunks:
        return 0

    embedder = get_embedder()
    vectors = embedder.encode([c.text for c in all_new_chunks], normalize_embeddings=True)
    vector_size = len(vectors[0])

    client = get_qdrant_client()
    _ensure_collection(client, settings.collection_name, vector_size)

    points = [
        PointStruct(
            id=chunk.chunk_id,
            vector=vec.tolist(),
            payload=chunk.model_dump(),
        )
        for chunk, vec in zip(all_new_chunks, vectors)
    ]
    client.upsert(collection_name=settings.collection_name, points=points)

    # Merge with any existing BM25 corpus so incremental uploads work seamlessly
    bm25_path = Path(settings.bm25_path)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    existing_chunks: dict[str, DocumentChunk] = {}
    if bm25_path.exists():
        with bm25_path.open("rb") as f:
            saved = pickle.load(f)
            for c in saved.get("chunks", []):
                existing_chunks[c.chunk_id] = c

    for c in all_new_chunks:
        existing_chunks[c.chunk_id] = c

    corpus_chunks = list(existing_chunks.values())
    tokenized_corpus = [tokenize(c.text) for c in corpus_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    with bm25_path.open("wb") as f:
        pickle.dump({"bm25": bm25, "chunks": corpus_chunks}, f)

    return len(all_new_chunks)
