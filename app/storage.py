"""SQLite persistence for conversations, messages, and per-conversation documents."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.config import BASE_DIR

DB_PATH = BASE_DIR / "data" / "app.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they do not exist."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def create_conversation(title: str = "New chat") -> dict:
    cid = uuid.uuid4().hex
    now = _utc_now()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (cid, title, now, now),
        )
    return {"id": cid, "title": title, "created_at": now, "updated_at": now}


def list_conversations() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conversation_id: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
    return dict(row) if row else None


def update_conversation_title(conversation_id: str, title: str) -> None:
    now = _utc_now()
    with get_conn() as conn:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title[:80], now, conversation_id),
        )


def touch_conversation(conversation_id: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (_utc_now(), conversation_id),
        )


def delete_conversation_record(conversation_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM documents WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def add_message(conversation_id: str, role: str, content: str, meta: dict | None = None) -> dict:
    mid = uuid.uuid4().hex
    now = _utc_now()
    meta_str = json.dumps(meta or {})
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (id, conversation_id, role, content, meta_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (mid, conversation_id, role, content, meta_str, now),
        )
    touch_conversation(conversation_id)
    return {
        "id": mid,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "meta": meta or {},
        "created_at": now,
    }


def list_messages(conversation_id: str) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, conversation_id, role, content, meta_json, created_at FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
            (conversation_id,),
        ).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["meta"] = json.loads(item.pop("meta_json", "{}"))
        result.append(item)
    return result


def add_document_record(conversation_id: str, filename: str, chunk_count: int, file_path: str) -> dict:
    did = uuid.uuid4().hex
    now = _utc_now()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO documents (id, conversation_id, filename, chunk_count, file_path, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (did, conversation_id, filename, chunk_count, file_path, now),
        )
    touch_conversation(conversation_id)
    return {
        "id": did,
        "conversation_id": conversation_id,
        "filename": filename,
        "chunk_count": chunk_count,
        "file_path": file_path,
        "created_at": now,
    }


def list_documents(conversation_id: str) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, conversation_id, filename, chunk_count, created_at FROM documents WHERE conversation_id = ? ORDER BY created_at DESC",
            (conversation_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_document(doc_id: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, conversation_id, filename, chunk_count, file_path, created_at FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
    return dict(row) if row else None


def delete_document_record(doc_id: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
