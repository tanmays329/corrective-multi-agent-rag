"""Document ingestion: PDF/text parsing, chunking, per-conversation Qdrant indexing, and BM25 persistence."""

from __future__ import annotations

import hashlib
import pickle
import re
import shutil
from pathlib import Path

import pymupdf
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.config import BASE_DIR, get_settings


class DocumentChunk(BaseModel):
    """Represents an indexed text chunk with conversation and citation metadata."""

    chunk_id: str
    conversation_id: str
    doc_id: str
    text: str
    source: str
    page: int = 1


_embedder: SentenceTransformer | None = None
_qdrant_client: QdrantClient | None = None


def get_embedder() -> SentenceTransformer:
    """Lazy-load and cache the dense embedding model (preferring local cache for instant offline startup)."""
    global _embedder
    if _embedder is None:
        settings = get_settings()
        try:
            _embedder = SentenceTransformer(settings.embedding_model, local_files_only=True)
        except Exception:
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


def get_bm25_path(conversation_id: str) -> Path:
    """Return the per-conversation BM25 index file path."""
    bm25_dir = BASE_DIR / "data" / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    return bm25_dir / f"{conversation_id}.pkl"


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


def extract_chunks_from_file(file_path: Path, conversation_id: str, doc_id: str) -> list[DocumentChunk]:
    """Extract DocumentChunks from a PDF, TXT, or Markdown file."""
    chunks: list[DocumentChunk] = []
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        with pymupdf.open(file_path) as doc:
            for page_idx, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                for i, piece in enumerate(chunk_text(page_text)):
                    cid = hashlib.md5(
                        f"{conversation_id}:{doc_id}:{page_idx}:{i}:{piece[:40]}".encode()
                    ).hexdigest()
                    chunks.append(
                        DocumentChunk(
                            chunk_id=cid,
                            conversation_id=conversation_id,
                            doc_id=doc_id,
                            text=piece,
                            source=file_path.name,
                            page=page_idx,
                        )
                    )
    elif suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        for i, piece in enumerate(chunk_text(content)):
            cid = hashlib.md5(
                f"{conversation_id}:{doc_id}:1:{i}:{piece[:40]}".encode()
            ).hexdigest()
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    conversation_id=conversation_id,
                    doc_id=doc_id,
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


def _save_bm25_corpus(conversation_id: str, chunks: list[DocumentChunk]) -> None:
    bm25_path = get_bm25_path(conversation_id)
    if not chunks:
        if bm25_path.exists():
            bm25_path.unlink()
        return
    tokenized = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    with bm25_path.open("wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)


def _load_bm25_chunks(conversation_id: str) -> list[DocumentChunk]:
    bm25_path = get_bm25_path(conversation_id)
    if not bm25_path.exists():
        return []
    with bm25_path.open("rb") as f:
        saved = pickle.load(f)
    return list(saved.get("chunks", []))


def index_file_for_conversation(file_path: Path, conversation_id: str, doc_id: str) -> int:
    """Ingest a single file scoped to a specific conversation_id."""
    settings = get_settings()
    new_chunks = extract_chunks_from_file(file_path, conversation_id=conversation_id, doc_id=doc_id)
    if not new_chunks:
        return 0

    embedder = get_embedder()
    vectors = embedder.encode([c.text for c in new_chunks], normalize_embeddings=True)
    vector_size = len(vectors[0])

    client = get_qdrant_client()
    _ensure_collection(client, settings.collection_name, vector_size)

    points = [
        PointStruct(
            id=chunk.chunk_id,
            vector=vec.tolist(),
            payload=chunk.model_dump(),
        )
        for chunk, vec in zip(new_chunks, vectors)
    ]
    client.upsert(collection_name=settings.collection_name, points=points)

    existing_chunks = {c.chunk_id: c for c in _load_bm25_chunks(conversation_id)}
    for c in new_chunks:
        existing_chunks[c.chunk_id] = c
    _save_bm25_corpus(conversation_id, list(existing_chunks.values()))

    return len(new_chunks)


def delete_document_chunks(conversation_id: str, doc_id: str) -> None:
    """Delete all Qdrant and BM25 chunks belonging to a specific document."""
    settings = get_settings()
    client = get_qdrant_client()
    existing = {c.name for c in client.get_collections().collections}
    if settings.collection_name in existing:
        client.delete(
            collection_name=settings.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(key="conversation_id", match=MatchValue(value=conversation_id)),
                        FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                    ]
                )
            ),
        )

    remaining = [c for c in _load_bm25_chunks(conversation_id) if c.doc_id != doc_id]
    _save_bm25_corpus(conversation_id, remaining)


def clear_conversation_chunks(conversation_id: str) -> None:
    """Delete all chunks, BM25 index, and uploaded files for a conversation."""
    settings = get_settings()
    client = get_qdrant_client()
    existing = {c.name for c in client.get_collections().collections}
    if settings.collection_name in existing:
        client.delete(
            collection_name=settings.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="conversation_id", match=MatchValue(value=conversation_id))]
                )
            ),
        )

    bm25_path = get_bm25_path(conversation_id)
    if bm25_path.exists():
        bm25_path.unlink()

    upload_dir = BASE_DIR / "data" / "uploads" / conversation_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)


def clear_all_chunks() -> None:
    """Wipe all Qdrant collections, legacy BM25 index, and per-conversation BM25 files."""
    settings = get_settings()
    client = get_qdrant_client()
    existing = {c.name for c in client.get_collections().collections}
    if settings.collection_name in existing:
        client.delete_collection(collection_name=settings.collection_name)

    legacy_bm25 = Path(settings.bm25_path)
    if legacy_bm25.exists():
        legacy_bm25.unlink()

    bm25_dir = BASE_DIR / "data" / "bm25"
    if bm25_dir.exists():
        shutil.rmtree(bm25_dir, ignore_errors=True)

    uploads_dir = BASE_DIR / "data" / "uploads"
    if uploads_dir.exists():
        shutil.rmtree(uploads_dir, ignore_errors=True)
