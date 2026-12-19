"""Research Workbench UI for the Self-Correcting Multi-Agent RAG System."""

from __future__ import annotations

import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Veritas CRAG — Research & Fact-Checking Workbench",
    page_icon=":material/verified:",
    layout="wide",
)

# Session state initialization
chats: dict[str, list[dict]] = st.session_state.setdefault("chats", {})
open_id: str = st.session_state.setdefault("chat_id", uuid.uuid4().hex)
messages: list[dict] = chats.setdefault(open_id, [])


def open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def new_chat() -> None:
    if chats.get(st.session_state.chat_id):
        st.session_state.chat_id = uuid.uuid4().hex


@st.cache_data(ttl=10)
def fetch_index_status() -> tuple[bool, int]:
    """Fetch backend health and indexed chunk count."""
    try:
        resp = requests.get(f"{API_URL}/status", timeout=4)
        if resp.ok:
            return True, int(resp.json().get("indexed_chunks", 0))
    except requests.RequestException:
        pass
    return False, 0


def parse_trace_step(raw_step: str) -> tuple[str, str]:
    """Split 'NodeName: detail' into clean label and detail."""
    if ":" in raw_step:
        node, detail = raw_step.split(":", 1)
        return node.strip(), detail.strip()
    return "Step", raw_step.strip()


def render_assistant_message(msg: dict) -> None:
    """Render an assistant response with timeline trace, verification badges, and citations."""
    data = msg["data"]

    # 1. Compact agent execution timeline
    trace = data.get("trace", [])
    if trace:
        latency_s = data.get("latency_ms", 0) / 1000.0
        summary_label = f"Verified across {len(trace)} agent steps in {latency_s:.1f}s"
        with st.status(summary_label, type="compact", state="complete"):
            for raw_step in trace:
                label, detail = parse_trace_step(raw_step)
                with st.status(label, type="step", state="complete"):
                    st.caption(detail)

    # 2. Main synthesized answer
    st.markdown(data.get("final_answer", ""))

    # 3. Verification status badges
    with st.container(horizontal=True):
        if data.get("is_grounded"):
            st.badge("Grounded", icon=":material/verified:", color="green")
        else:
            st.badge("Self-corrected", icon=":material/auto_fix_high:", color="orange")

        relevance = data.get("relevance_ratio", 0.0)
        st.badge(f"Relevance {relevance:.0%}", icon=":material/analytics:", color="blue")

        if data.get("web_search_used"):
            st.badge("Web fallback", icon=":material/travel_explore:", color="orange")
        else:
            st.badge("Local corpus", icon=":material/database:", color="gray")

        st.badge(f"{data.get('latency_ms', 0):.0f} ms", icon=":material/schedule:", color="gray")

    # 4. Evidence & decomposition tabs (only render when relevant)
    citations = data.get("citations", [])
    sub_questions = data.get("sub_questions", [])
    if citations or sub_questions:
        tab_labels = []
        if citations:
            tab_labels.append(f"Citations ({len(citations)})")
        if sub_questions:
            tab_labels.append(f"Query plan ({len(sub_questions)})")

        tabs = st.tabs(tab_labels)
        tab_idx = 0

        if citations:
            with tabs[tab_idx]:
                for cit in citations:
                    with st.container(border=True):
                        with st.container(horizontal=True):
                            st.markdown(f"**[{cit['index']}] {cit['source']}**")
                            st.badge(f"Page {cit['page']}", color="gray")
                            st.badge(cit["retrieval_method"], color="blue")
                            st.badge(f"Score {cit['score']:.3f}", color="gray")
                        st.caption(cit["excerpt"])
            tab_idx += 1

        if sub_questions:
            with tabs[tab_idx]:
                for i, sq in enumerate(sub_questions, start=1):
                    st.markdown(f"{i}. {sq}")

    st.feedback("thumbs", key=f"feedback_{msg['id']}", persist_state="session")


# --- Sidebar: Workspace Navigation & Knowledge Base ---
with st.sidebar:
    st.subheader("Veritas CRAG", icon=":material/verified:")
    st.caption("Self-correcting multi-agent research workbench")

    st.button(
        "New research session",
        icon=":material/add_comment:",
        width="stretch",
        on_click=new_chat,
    )

    st.space("small")

    # Knowledge Base Panel
    backend_ok, indexed_chunks = fetch_index_status()
    with st.container(border=True):
        st.markdown("**Knowledge base**")
        if backend_ok:
            with st.container(horizontal=True):
                st.badge("API online", icon=":material/check_circle:", color="green")
                st.badge(f"{indexed_chunks} chunks", icon=":material/database:", color="blue")
        else:
            st.badge("API offline", icon=":material/error:", color="red")
            st.caption(f"Start FastAPI at `{API_URL}`")

        uploaded_files = st.file_uploader(
            "Upload research documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if st.button(
            "Index documents",
            icon=":material/upload_file:",
            type="primary",
            width="stretch",
            disabled=not uploaded_files or not backend_ok,
        ):
            with st.spinner("Chunking and indexing into Qdrant + BM25..."):
                files_payload = [
                    ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                    for f in uploaded_files
                ]
                try:
                    resp = requests.post(f"{API_URL}/ingest", files=files_payload, timeout=240)
                    if resp.ok:
                        res = resp.json()
                        fetch_index_status.clear()
                        st.toast(
                            f"Indexed {res['chunks_indexed']} chunks from {len(res['files_processed'])} file(s).",
                            icon=":material/check_circle:",
                        )
                        st.rerun()
                    else:
                        st.error(resp.json().get("detail", resp.text), icon=":material/error:")
                except requests.RequestException as exc:
                    st.error(f"Connection failed: {exc}", icon=":material/error:")

    # Recent Research Sessions
    recent_chats = [(cid, chat) for cid, chat in reversed(chats.items()) if chat]
    if recent_chats:
        st.space("small")
        st.caption("Recent sessions")
        with st.container(gap=None):
            for cid, chat in recent_chats[:8]:
                title = chat[0]["content"][:42]
                st.button(
                    f"**{title}**" if cid == open_id else title,
                    type="tertiary",
                    wrap=False,
                    width="stretch",
                    key=f"session_{cid}",
                    on_click=open_chat,
                    args=(cid,),
                )


# --- Main Research Workspace ---
if not messages:
    st.title("Research & fact-checking workbench", icon=":material/manage_search:")
    st.caption(
        "Queries are decomposed by a Planner, retrieved via Hybrid Search (Qdrant + BM25 + BGE Reranker), "
        "graded by a Critic, and verified by a Hallucination Guardrail."
    )

SUGGESTIONS = {
    ":material/article: Summarize core concepts": "Summarize the key concepts and definitions in the uploaded documents.",
    ":material/compare_arrows: Compare methods": "Compare the main algorithms or architectures discussed in the documents.",
    ":material/fact_check: Verify a specific claim": "What evidence in the documents supports or contradicts the primary thesis?",
}

prompt = st.chat_input(
    "Ask a complex or multi-hop research question...",
    submit_mode="disable",
)

if not messages:
    suggestion_slot = st.empty()
    selected = suggestion_slot.pills(
        "Sample queries",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestion_slot.empty()

# Render conversation history
for msg in messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant_message(msg)

# Handle new query submission
if prompt:
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.status(":shimmer[Running multi-agent verification pipeline]", type="compact") as live_status:
            try:
                resp = requests.post(f"{API_URL}/query", json={"query": prompt}, timeout=240)
                if resp.ok:
                    result_data = resp.json()
                    live_status.update(
                        label=f"Verified in {result_data.get('latency_ms', 0) / 1000.0:.1f}s",
                        state="complete",
                    )
                else:
                    live_status.update(label="Verification failed", state="error")
                    st.error(f"Backend error: {resp.text}", icon=":material/error:")
                    result_data = None
            except requests.RequestException as exc:
                live_status.update(label="Backend unreachable", state="error")
                st.error(f"Could not reach FastAPI backend at {API_URL}: {exc}", icon=":material/error:")
                result_data = None

        if result_data is not None:
            assistant_msg = {"id": uuid.uuid4().hex, "role": "assistant", "data": result_data}
            messages.append(assistant_msg)
            chats[open_id] = chats.pop(open_id)
            st.rerun()
