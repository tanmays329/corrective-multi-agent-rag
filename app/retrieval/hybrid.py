"""Per-conversation hybrid retrieval: Dense (Qdrant) + Sparse (BM25) + RRF + Cross-Encoder Reranking."""

from __future__ import annotations

import pickle

from pydantic import BaseModel
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import CrossEncoder

from app.config import get_settings
from app.retrieval.ingest import (
    DocumentChunk,
    get_bm25_path,
    get_embedder,
    get_qdrant_client,
    tokenize,
)


class RetrievedChunk(BaseModel):
    """A retrieved chunk with fusion/rerank scores and provenance."""

    chunk_id: str
    text: str
    source: str
    page: int = 1
    score: float = 0.0
    retrieval_method: str = "hybrid"


_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    """Lazy-load and cache the Cross-Encoder reranker (preferring local cache for instant offline startup)."""
    global _reranker
    if _reranker is None:
        settings = get_settings()
        try:
            _reranker = CrossEncoder(settings.reranker_model, local_files_only=True)
        except Exception:
            _reranker = CrossEncoder(settings.reranker_model)
    return _reranker


def _dense_search(query: str, conversation_id: str, top_k: int) -> list[DocumentChunk]:
    settings = get_settings()
    client = get_qdrant_client()
    existing = {c.name for c in client.get_collections().collections}
    if settings.collection_name not in existing:
        return []

    embedder = get_embedder()
    query_vec = embedder.encode(query, normalize_embeddings=True).tolist()
    response = client.query_points(
        collection_name=settings.collection_name,
        query=query_vec,
        query_filter=Filter(
            must=[FieldCondition(key="conversation_id", match=MatchValue(value=conversation_id))]
        ),
        limit=top_k,
        with_payload=True,
    )
    results: list[DocumentChunk] = []
    for pt in response.points:
        if pt.payload and pt.payload.get("conversation_id") == conversation_id:
            results.append(DocumentChunk(**pt.payload))
    return results


def _bm25_search(query: str, conversation_id: str, top_k: int) -> list[DocumentChunk]:
    bm25_path = get_bm25_path(conversation_id)
    if not bm25_path.exists():
        return []

    with bm25_path.open("rb") as f:
        saved = pickle.load(f)

    bm25 = saved["bm25"]
    chunks: list[DocumentChunk] = saved["chunks"]
    if not chunks:
        return []

    scores = bm25.get_scores(tokenize(query))
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [chunks[i] for i in ranked_indices if scores[i] > 0]


def reciprocal_rank_fusion(
    dense_results: list[DocumentChunk],
    sparse_results: list[DocumentChunk],
    k: int = 60,
) -> list[DocumentChunk]:
    """Fuse dense and sparse rankings using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    chunk_map: dict[str, DocumentChunk] = {}

    for rank, chunk in enumerate(dense_results, start=1):
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        chunk_map[chunk.chunk_id] = chunk

    for rank, chunk in enumerate(sparse_results, start=1):
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        chunk_map[chunk.chunk_id] = chunk

    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    return [chunk_map[cid] for cid in sorted_ids]


def hybrid_retrieve(
    query: str,
    conversation_id: str,
    use_reranker: bool = True,
) -> list[RetrievedChunk]:
    """Run per-conversation hybrid search (Dense + BM25 + RRF) and optionally rerank."""
    settings = get_settings()
    dense = _dense_search(query, conversation_id=conversation_id, top_k=settings.top_k_retrieval)
    sparse = _bm25_search(query, conversation_id=conversation_id, top_k=settings.top_k_retrieval)
    fused = reciprocal_rank_fusion(dense, sparse)[: settings.top_k_retrieval]

    if not fused:
        return []

    if not use_reranker:
        return [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                text=c.text,
                source=c.source,
                page=c.page,
                score=1.0 / (idx + 1),
                retrieval_method="hybrid_rrf",
            )
            for idx, c in enumerate(fused[: settings.top_k_rerank])
        ]

    reranker = get_reranker()
    pairs = [(query, c.text) for c in fused]
    rerank_scores = reranker.predict(pairs)

    scored = sorted(
        zip(fused, rerank_scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )[: settings.top_k_rerank]

    return [
        RetrievedChunk(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            source=chunk.source,
            page=chunk.page,
            score=float(score),
            retrieval_method="hybrid_reranked",
        )
        for chunk, score in scored
    ]
