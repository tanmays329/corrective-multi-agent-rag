# Self-Correcting Multi-Agent Research & Fact-Checking System (CRAG)

An end-to-end **Corrective RAG (CRAG) + Multi-Agent** system built with **LangGraph**, **Hybrid Search (Qdrant + BM25 + RRF)**, **BGE Cross-Encoder Reranking**, **Web Search Fallback**, a **Hallucination Guardrail**, and **RAGAS Ablation Evaluation**.

## Architecture

```text
User Query
   │
   ▼
Planner Agent (Decomposes into 1–4 atomic sub-questions)
   │
   ▼
Hybrid Retriever (Dense BGE + Sparse BM25 + RRF + BGE Cross-Encoder Reranker)
   │
   ▼
Relevance Grader (Critic Agent)
   ├── [relevance_ratio >= 0.6] ──────────────────────────────┐
   ├── [low confidence & retries < max] ──► Query Rewriter ──► (Loop to Retriever)
   └── [retries exhausted] ──► Web Search Fallback (DuckDuckGo / Tavily)
                                                              │
                                                              ▼
Synthesizer Agent (Generates inline-cited draft answer)
   │
   ▼
Hallucination & Faithfulness Guardrail (Verifies every claim against citations)
   │
   ▼
Verified Answer + Live Agent Trace
```

## Quickstart

### 1. Create a virtual environment & install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure environment variables
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set `LLM_PROVIDER` (`gemini`, `groq`, or `ollama`) along with your API key.

### 3. Run the FastAPI Backend
```powershell
uvicorn app.api:app --reload --port 8000
```

### 4. Run the Streamlit UI (in a second terminal)
```powershell
streamlit run ui/streamlit_app.py
```

### 5. Run the RAGAS Ablation Benchmark
Upload your domain PDFs (or add a HotpotQA subset to `eval/sample_dataset.json`), then run:
```powershell
python -m eval.run_ablation
```
Results are saved to `eval/results_summary.md`.
