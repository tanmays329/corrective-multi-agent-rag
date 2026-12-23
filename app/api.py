"""FastAPI backend for Kora — Local-First Multi-Agent Document Assistant."""

from __future__ import annotations

import shutil
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import BASE_DIR, get_settings
from app.graph.workflow import run_crag_query
from app.retrieval.ingest import (
    clear_all_chunks,
    clear_conversation_chunks,
    delete_document_chunks,
    index_file_for_conversation,
)
from app.storage import (
    add_document_record,
    add_message,
    create_conversation,
    delete_conversation_record,
    delete_document_record,
    get_conversation,
    get_document,
    init_db,
    list_conversations,
    list_documents,
    list_messages,
    update_conversation_title,
)

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Kora — Private Document Assistant",
    description="Per-conversation isolated Corrective RAG with local-first privacy mode",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateConversationRequest(BaseModel):
    title: str = "New chat"


class QueryRequest(BaseModel):
    query: str
    local_only: bool = True
    provider: str | None = None


def _check_ollama_running() -> tuple[bool, list[str]]:
    settings = get_settings()
    try:
        req = urllib.request.Request(f"{settings.ollama_base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status == 200:
                import json

                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return True, models
    except Exception:
        pass
    return False, []


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/system/status")
def system_status() -> dict:
    """Return available LLM providers and local Ollama status."""
    settings = get_settings()
    ollama_up, ollama_models = _check_ollama_running()
    return {
        "default_provider": settings.llm_provider,
        "ollama_running": ollama_up,
        "ollama_models": ollama_models,
        "gemini_configured": bool(settings.google_api_key and settings.google_api_key != "your_gemini_api_key_here"),
        "groq_configured": bool(settings.groq_api_key and settings.groq_api_key != "your_groq_api_key_here"),
    }


@app.post("/api/system/clear-all-chunks")
def wipe_all_chunks() -> dict[str, str]:
    """Delete all vector/BM25 chunks across all sessions (including any legacy global chunks)."""
    clear_all_chunks()
    return {"status": "cleared"}


@app.get("/api/conversations")
def api_list_conversations() -> list[dict]:
    return list_conversations()


@app.post("/api/conversations")
def api_create_conversation(payload: CreateConversationRequest | None = None) -> dict:
    title = payload.title if payload else "New chat"
    conv = create_conversation(title=title)
    return {**conv, "messages": [], "documents": []}


@app.get("/api/conversations/{conversation_id}")
def api_get_conversation(conversation_id: str) -> dict:
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {
        **conv,
        "messages": list_messages(conversation_id),
        "documents": list_documents(conversation_id),
    }


@app.delete("/api/conversations/{conversation_id}")
def api_delete_conversation(conversation_id: str) -> dict[str, str]:
    clear_conversation_chunks(conversation_id)
    delete_conversation_record(conversation_id)
    return {"status": "deleted"}


@app.post("/api/conversations/{conversation_id}/ingest")
async def api_ingest_documents(
    conversation_id: str,
    files: list[UploadFile] = File(...),
) -> dict:
    """Upload and index documents strictly for this conversation."""
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    conv_upload_dir = UPLOAD_DIR / conversation_id
    conv_upload_dir.mkdir(parents=True, exist_ok=True)

    added_docs: list[dict] = []
    total_chunks = 0

    for upload in files:
        if not upload.filename:
            continue
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in {".pdf", ".txt", ".md"}:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

        dest = conv_upload_dir / upload.filename
        with dest.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)

        doc_record = add_document_record(
            conversation_id=conversation_id,
            filename=upload.filename,
            chunk_count=0,
            file_path=str(dest),
        )
        chunk_count = index_file_for_conversation(
            file_path=dest,
            conversation_id=conversation_id,
            doc_id=doc_record["id"],
        )
        if chunk_count == 0:
            delete_document_record(doc_record["id"])
            dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail=f"No selectable text found in '{upload.filename}'. If it is a scanned PDF, run OCR first.",
            )

        # Update chunk count in SQLite
        from app.storage import get_conn

        with get_conn() as conn:
            conn.execute("UPDATE documents SET chunk_count = ? WHERE id = ?", (chunk_count, doc_record["id"]))
        doc_record["chunk_count"] = chunk_count
        added_docs.append(doc_record)
        total_chunks += chunk_count

    return {"documents": added_docs, "chunks_indexed": total_chunks}


@app.delete("/api/conversations/{conversation_id}/documents/{doc_id}")
def api_delete_document(conversation_id: str, doc_id: str) -> dict[str, str]:
    """Delete a single document and its chunks from this conversation."""
    doc = get_document(doc_id)
    if not doc or doc["conversation_id"] != conversation_id:
        raise HTTPException(status_code=404, detail="Document not found.")

    delete_document_chunks(conversation_id=conversation_id, doc_id=doc_id)
    Path(doc["file_path"]).unlink(missing_ok=True)
    delete_document_record(doc_id)
    return {"status": "deleted"}


@app.delete("/api/conversations/{conversation_id}/documents")
def api_clear_conversation_documents(conversation_id: str) -> dict[str, str]:
    """Delete all documents and chunks associated with this conversation."""
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    clear_conversation_chunks(conversation_id)
    from app.storage import get_conn

    with get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE conversation_id = ?", (conversation_id,))
    return {"status": "cleared"}


@app.post("/api/conversations/{conversation_id}/query")
def api_query_conversation(conversation_id: str, payload: QueryRequest) -> dict:
    """Run CRAG scoped strictly to this conversation's uploaded documents."""
    conv = get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    query_text = payload.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    existing_msgs = list_messages(conversation_id)
    if not existing_msgs:
        update_conversation_title(conversation_id, query_text[:55])

    user_msg = add_message(conversation_id, "user", query_text)

    t0 = time.perf_counter()
    try:
        state = run_crag_query(
            query=query_text,
            conversation_id=conversation_id,
            local_only=payload.local_only,
            provider_override=payload.provider,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    citations = [
        {
            "index": idx + 1,
            "source": c.source,
            "page": c.page,
            "retrieval_method": c.retrieval_method,
            "score": round(c.score, 4),
            "excerpt": c.text,
        }
        for idx, c in enumerate(state.get("relevant_chunks", []))
    ]

    meta = {
        "is_grounded": state.get("is_grounded", False),
        "web_search_used": state.get("web_search_used", False),
        "latency_ms": latency_ms,
        "citations": citations,
        "trace": state.get("trace", []),
    }
    assistant_msg = add_message(conversation_id, "assistant", state.get("final_answer", ""), meta=meta)

    return {
        "user_message": user_msg,
        "assistant_message": assistant_msg,
        "title": get_conversation(conversation_id)["title"],
    }


# Serve built React frontend if present
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
