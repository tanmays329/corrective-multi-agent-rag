# Kora — Local-First Multi-Agent Corrective RAG Assistant

> **Ask your documents, privately.** A full-stack, per-conversation isolated **Corrective RAG (CRAG)** application built with **LangGraph**, **FastAPI**, **React + Tailwind CSS**, **Qdrant**, **BM25**, **BGE Cross-Encoder Reranking**, and **RAGAS**.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1c3c3c.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%20%2B%20Tailwind-61dafb.svg)](https://react.dev/)

---

## Why Kora?

Standard RAG demos suffer from three production gaps:
1. **Cross-document leakage:** Uploaded files pile into a single global vector index across unrelated chats.
2. **Silent hallucinations:** Linear `retrieve → generate` chains blindly trust low-relevance chunks and extrapolate unsupported facts.
3. **Cloud lock-in:** Queries and private documents are forced through external providers even when local inference is preferred.

**Kora** solves all three with **per-conversation vector/BM25 isolation**, a **cyclic LangGraph self-correction loop**, and **local-first execution**.

---

## Key Features

* **Per-Conversation Isolation:** Every chat maintains its own Qdrant payload filter (`conversation_id`), dedicated BM25 corpus (`data/bm25/{conversation_id}.pkl`), and SQLite history (`data/app.db`). Starting a **New chat** guarantees a clean slate with zero cross-chat chunk leakage.
* **Granular Knowledge Control:** Drag-and-drop `.pdf`, `.txt`, or `.md` files per chat, remove individual documents, clear all documents in a conversation, or wipe all stored chunks in one click.
* **Local-First Privacy Mode:** A **Local-only answers** toggle (`On` by default) restricts synthesis strictly to uploaded documents with no external web search, and auto-detects **Ollama** for 100% offline inference (with optional Gemini/Groq switching).
* **Interactive Research UI:** Clean React + Tailwind workspace featuring Light/Dark mode, a **Stop** button (`AbortController`) to cancel in-flight queries, a slide-over **Sources** citation drawer, and an expandable **Steps** execution trace.
* **Cyclic Corrective RAG (CRAG) Pipeline:**
  * **Planner Agent:** Decomposes complex/multi-hop queries into 1–4 atomic sub-questions.
  * **Hybrid Retriever:** Fuses Dense (`BAAI/bge-small-en-v1.5`) + Sparse (`BM25Okapi`) via **Reciprocal Rank Fusion (RRF, `k=60`)**, then reranks with `BAAI/bge-reranker-base`.
  * **Relevance Critic:** Grades retrieved chunks; triggers **Query Rewriting** (up to 2 retries) or optional **Web Search Fallback** (Wikipedia + DuckDuckGo / Tavily) when confidence falls below `0.60`.
  * **Hallucination Guardrail:** Verifies every claim in the draft answer against cited chunks and strips/corrects unsupported extrapolations.

---

## System Architecture

```mermaid
flowchart TD
    UI["React + Tailwind UI (Kora)"] -->|"/api/conversations/{id}/ingest & query"| API["FastAPI + SQLite"]
    API --> P["1. Planner Agent (Query Decomposition)"]
    P --> R["2. Hybrid Retriever (Qdrant Dense + BM25 Sparse + RRF + BGE Reranker)"]
    R --> G{"3. Relevance Critic (ratio >= 0.60?)"}
    G -->|"Yes"| S["4. Synthesizer Agent (Inline Citations)"]
    G -->|"No & retries < 2"| RW["Query Rewriter"]
    RW --> R
    G -->|"Retries exhausted & Local-only OFF"| W["Web Fallback (Wikipedia + DuckDuckGo / Tavily)"]
    W --> S
    G -->|"Retries exhausted & Local-only ON"| S
    S --> H["5. Hallucination Guardrail (Claim Verification)"]
    H -->|"Grounded or 1 correction pass"| OUT(["Verified Answer + Citations + Trace"])
```

---

## RAGAS Ablation Benchmark

Evaluated on a 15-query subset of [`eval/sample_dataset.json`](eval/sample_dataset.json) against [`eval/benchmark_corpus.pdf`](eval/benchmark_corpus.pdf) (`local_only=True`, `gemini-3.5-flash-lite`, `BAAI/bge-small-en-v1.5` embeddings; averaged over non-timed-out RAGAS judge evaluations):

| Pipeline | Faithfulness | Answer Relevancy | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| **1. Naive Dense RAG** | `0.9667` | `0.9316` | `3740.8` |
| **2. Hybrid + Reranker** | `0.9778` | `0.8794` | `5258.8` |
| **3. Full Self-Correcting CRAG** | **`1.0000`** | **`0.9790`** | `38817.9` |

**Takeaway:** Adding the Relevance Critic and Hallucination Guardrail raised **Faithfulness to `1.0000`** and **Answer Relevancy to `0.9790`**, trading higher multi-agent latency (`~38.8s` vs `~3.7s`) for verified, zero-hallucination responses.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Orchestration** | LangGraph (`StateGraph`), LangChain Core, Pydantic v2 |
| **Retrieval & Reranking** | Qdrant (local embedded), `rank-bm25`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base` |
| **LLMs** | Ollama (local offline), Google Gemini, Groq |
| **Document Parsing** | PyMuPDF (`pymupdf`) |
| **Backend & Persistence** | FastAPI, Uvicorn, SQLite (`app/storage.py`) |
| **Frontend** | React 18, Vite, Tailwind CSS v4, Lucide Icons |
| **Evaluation** | RAGAS (`faithfulness`, `answer_relevancy`), HuggingFace `datasets` |

---

## Quickstart

### 1. Create a virtual environment & install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure environment
```powershell
Copy-Item .env.example .env
```
* **100% Local (Offline):** Install [Ollama](https://ollama.com/), run `ollama pull llama3.1:8b`, and set `LLM_PROVIDER=ollama` in `.env`.
* **Cloud Free Tier:** Set `LLM_PROVIDER=gemini` (with `GOOGLE_API_KEY`) or `LLM_PROVIDER=groq` (with `GROQ_API_KEY`).

### 3. Build the frontend (optional — prebuilt `frontend/dist` is included)
```powershell
npm --prefix frontend install
npm --prefix frontend run build
```

### 4. Start Kora
```powershell
uvicorn app.api:app --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

### 5. Run the RAGAS Ablation Benchmark
```powershell
python -m eval.run_ablation
```
Results are saved to [`eval/results_summary.md`](eval/results_summary.md).

---

## Project Structure

```text
├── app/
│   ├── api.py                 # FastAPI endpoints, SPA serving & Ollama detection
│   ├── config.py              # Pydantic settings & multi-provider LLM factory
│   ├── storage.py             # SQLite persistence (conversations, messages, documents)
│   ├── graph/
│   │   ├── state.py           # GraphState & structured-output Pydantic schemas
│   │   ├── nodes.py           # Planner, Retriever, Grader, Rewriter, Web, Synthesizer, Guardrail
│   │   └── workflow.py        # Cyclic LangGraph StateGraph & conditional routing
│   └── retrieval/
│       ├── ingest.py          # PyMuPDF chunking, Qdrant upsert/delete, per-chat BM25
│       └── hybrid.py          # Dense + BM25 + RRF + Cross-Encoder reranking
├── eval/
│   ├── benchmark_corpus.pdf   # 6-page multi-domain technical PDF
│   ├── sample_dataset.json    # 30 ground-truth Q&A pairs
│   ├── run_ablation.py        # 3-pipeline RAGAS ablation script
│   └── results_summary.md     # Benchmark output table
└── frontend/
    └── src/
        ├── App.jsx            # Kora React workspace (chat, dropzone, stop, sources drawer)
        └── components/KoraLogo.jsx
```
