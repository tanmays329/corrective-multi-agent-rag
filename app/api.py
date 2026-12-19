"""FastAPI backend for document ingestion and Self-Correcting Multi-Agent RAG queries."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.config import BASE_DIR, get_settings
from app.graph.workflow import run_crag_query
from app.retrieval.ingest import get_qdrant_client, index_files

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Self-Correcting Multi-Agent RAG API",
    description="Corrective RAG (CRAG) + Hybrid Search + Cross-Encoder Reranking + Hallucination Guardrail",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    query: str


class CitationItem(BaseModel):
    index: int
    source: str
    page: int
    retrieval_method: str
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    query: str
    final_answer: str
    sub_questions: list[str]
    is_grounded: bool
    unsupported_claims: list[str]
    web_search_used: bool
    relevance_ratio: float
    retry_count: int
    latency_ms: float
    trace: list[str]
    citations: list[CitationItem]


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/status")
def index_status() -> dict[str, int]:
    """Return the number of chunks currently indexed in Qdrant."""
    settings = get_settings()
    client = get_qdrant_client()
    existing = {c.name for c in client.get_collections().collections}
    if settings.collection_name not in existing:
        return {"indexed_chunks": 0}
    info = client.get_collection(settings.collection_name)
    return {"indexed_chunks": int(info.points_count or 0)}


@app.post("/ingest")
async def ingest_documents(files: list[UploadFile] = File(...)) -> dict[str, int | list[str]]:
    """Upload and index PDF/TXT/MD files into Qdrant + BM25."""
    saved_paths: list[Path] = []
    for upload in files:
        if not upload.filename:
            continue
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in {".pdf", ".txt", ".md"}:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

        dest = UPLOAD_DIR / upload.filename
        with dest.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        saved_paths.append(dest)

    if not saved_paths:
        raise HTTPException(status_code=400, detail="No valid files uploaded.")

    chunks_indexed = index_files(saved_paths)
    if chunks_indexed == 0:
        raise HTTPException(
            status_code=422,
            detail="No selectable text could be extracted from the uploaded file(s). If it is a scanned image PDF, run OCR first.",
        )
    return {"files_processed": [p.name for p in saved_paths], "chunks_indexed": chunks_indexed}


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest) -> QueryResponse:
    """Run the corrective multi-agent RAG workflow."""
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    t0 = time.perf_counter()
    state = run_crag_query(payload.query.strip())
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    citations = [
        CitationItem(
            index=idx,
            source=c.source,
            page=c.page,
            retrieval_method=c.retrieval_method,
            score=round(c.score, 4),
            excerpt=c.text[:350] + ("..." if len(c.text) > 350 else ""),
        )
        for idx, c in enumerate(state.get("relevant_chunks", []))
    ]

    return QueryResponse(
        query=payload.query,
        final_answer=state.get("final_answer", ""),
        sub_questions=state.get("sub_questions", []),
        is_grounded=state.get("is_grounded", False),
        unsupported_claims=state.get("unsupported_claims", []),
        web_search_used=state.get("web_search_used", False),
        relevance_ratio=round(state.get("relevance_ratio", 0.0), 3),
        retry_count=state.get("retry_count", 0),
        latency_ms=latency_ms,
        trace=state.get("trace", []),
        citations=citations,
    )
