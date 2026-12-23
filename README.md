# Kora — Local-First Multi-Agent Research & Fact-Checking Assistant

**Kora** is a privacy-first, per-conversation isolated **Corrective RAG (CRAG)** application built with **LangGraph**, **FastAPI**, **React + Tailwind CSS**, **Qdrant**, **BM25**, **BGE Cross-Encoder Reranking**, and **RAGAS**.

## Key Features
* **Per-Conversation Document Isolation:** Every chat has its own Qdrant payload filter (`conversation_id`) and dedicated BM25 index—starting a **New chat** gives a clean slate with zero cross-chat chunk leakage.
* **Granular Document Control:** Upload `.pdf`, `.txt`, or `.md` files per chat, remove individual documents, clear all docs in a chat, or wipe all stored chunks in one click.
* **Local-First Privacy Mode:** Toggle **Local-only answers** (`On` by default) to restrict answers strictly to uploaded documents, with automatic **Ollama** detection for 100% offline inference (plus optional Gemini/Groq support).
* **Self-Correcting Multi-Agent Pipeline (LangGraph):**
  * **Planner Agent** decomposes multi-hop queries into atomic sub-questions.
  * **Hybrid Retriever** fuses Dense (`BAAI/bge-small-en-v1.5`) + Sparse (`BM25`) via Reciprocal Rank Fusion (RRF) and reranks with `BAAI/bge-reranker-base`.
  * **Relevance Critic** grades chunks and triggers **Query Rewriting** (up to 2 retries) or optional **Web Fallback** when confidence is low.
  * **Hallucination Guardrail** verifies claims against cited passages before returning the final answer.

## Architecture

```mermaid
flowchart TD
    Q([User Query]) --> P[Planner Agent]
    P --> R[Hybrid Retriever: Qdrant + BM25 + RRF + BGE Reranker]
    R --> G{Relevance Critic}
    G -->|Ratio >= 0.6| S[Synthesizer Agent]
    G -->|Low confidence & retries < max| RW[Query Rewriter]
    RW --> R
    G -->|Retries exhausted & Web enabled| W[Web Search Fallback]
    W --> S
    S --> H[Hallucination Guardrail]
    H --> A([Verified Answer + Citations])
```

## RAGAS Ablation Benchmark

Evaluated on a 15-query subset of `eval/sample_dataset.json` against `eval/benchmark_corpus.pdf` (`local_only=True`, `gemini-3.5-flash-lite`, `BAAI/bge-small-en-v1.5` embeddings; non-timed-out RAGAS judge evaluations):

| Pipeline | Faithfulness | Answer Relevancy | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| **1. Naive Dense RAG** | 0.9667 | 0.9316 | 3740.8 |
| **2. Hybrid + Reranker** | 0.9778 | 0.8794 | 5258.8 |
| **3. Full Self-Correcting CRAG** | **1.0000** | **0.9790** | 38817.9 |

## Quickstart

### 1. Install Python dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure environment
```powershell
Copy-Item .env.example .env
```
Set `LLM_PROVIDER=ollama` (for 100% local offline use) or `gemini` / `groq` with your API key in `.env`.

### 3. Build frontend (optional if `frontend/dist` is already present)
```powershell
npm --prefix frontend install
npm --prefix frontend run build
```

### 4. Run Kora
```powershell
uvicorn app.api:app --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

### 5. Run the RAGAS Ablation Benchmark
```powershell
python -m eval.run_ablation
```
Results are saved to `eval/results_summary.md`.
