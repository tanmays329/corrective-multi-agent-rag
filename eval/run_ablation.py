"""Ablation benchmark comparing Naive RAG vs Hybrid+Rerank vs Full Self-Correcting CRAG."""

from __future__ import annotations

import json
import time
from pathlib import Path

from datasets import Dataset
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from qdrant_client import QdrantClient
from ragas import RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, faithfulness

import app.retrieval.ingest as ingest_mod
from app.config import BASE_DIR, get_llm
from app.graph.nodes import _extract_text
from app.graph.workflow import run_crag_query
from app.retrieval.hybrid import _dense_search, hybrid_retrieve
from app.retrieval.ingest import (
    clear_conversation_chunks,
    get_embedder,
    index_file_for_conversation,
)

EVAL_CONVERSATION_ID = "eval_benchmark"


class LocalBGEEmbeddings(Embeddings):
    """LangChain-compatible wrapper around our local BGE-small embedder for RAGAS."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = get_embedder().encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        return get_embedder().encode(text, normalize_embeddings=True).tolist()


def run_naive_rag(question: str) -> tuple[str, list[str], float]:
    """Baseline: dense retrieval only, no reranker, no CRAG, no guardrail."""
    t0 = time.perf_counter()
    chunks = _dense_search(question, conversation_id=EVAL_CONVERSATION_ID, top_k=5)
    contexts = [c.text for c in chunks]
    ctx_str = "\n\n".join(contexts) if contexts else "No context."

    llm = get_llm(temperature=0.0)
    resp = llm.invoke(
        [
            SystemMessage(content="Answer the question using the provided context."),
            HumanMessage(content=f"Context:\n{ctx_str}\n\nQuestion: {question}"),
        ]
    )
    latency = (time.perf_counter() - t0) * 1000
    return _extract_text(resp.content), contexts, latency


def run_hybrid_rag(question: str) -> tuple[str, list[str], float]:
    """Intermediate: Hybrid (Dense + BM25 + RRF) + Cross-Encoder Reranker, no CRAG."""
    t0 = time.perf_counter()
    chunks = hybrid_retrieve(question, conversation_id=EVAL_CONVERSATION_ID, use_reranker=True)
    contexts = [c.text for c in chunks]
    ctx_str = "\n\n".join(contexts) if contexts else "No context."

    llm = get_llm(temperature=0.0)
    resp = llm.invoke(
        [
            SystemMessage(content="Answer the question concisely using the provided context."),
            HumanMessage(content=f"Context:\n{ctx_str}\n\nQuestion: {question}"),
        ]
    )
    latency = (time.perf_counter() - t0) * 1000
    return _extract_text(resp.content), contexts, latency


def run_full_crag(question: str) -> tuple[str, list[str], float]:
    """Full system: Planner + Hybrid+Rerank + Grader + Rewriter + Guardrail (local_only=True)."""
    t0 = time.perf_counter()
    state = run_crag_query(
        question,
        conversation_id=EVAL_CONVERSATION_ID,
        local_only=True,
    )
    contexts = [c.text for c in state.get("relevant_chunks", [])]
    latency = (time.perf_counter() - t0) * 1000
    return state.get("final_answer", ""), contexts, latency


def evaluate_pipeline(name: str, runner, dataset: list[dict]) -> dict:
    """Execute a pipeline on the dataset and compute RAGAS scores."""
    print(f"\n--- Running {name} ({len(dataset)} queries) ---")
    questions, answers, contexts_list, ground_truths, latencies = [], [], [], [], []

    for idx, row in enumerate(dataset, start=1):
        q = row["question"]
        ans, ctxs, lat = runner(q)
        questions.append(q)
        answers.append(ans)
        contexts_list.append(ctxs if ctxs else ["No context retrieved."])
        ground_truths.append(row.get("ground_truth", ""))
        latencies.append(lat)
        if idx % 5 == 0 or idx == len(dataset):
            print(f"  Completed {idx}/{len(dataset)} queries...")

    hf_ds = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts_list,
            "ground_truth": ground_truths,
        }
    )

    ragas_llm = LangchainLLMWrapper(get_llm(temperature=0.0))
    ragas_emb = LangchainEmbeddingsWrapper(LocalBGEEmbeddings())

    scores = evaluate(
        hf_ds,
        metrics=[faithfulness, answer_relevancy],
        llm=ragas_llm,
        embeddings=ragas_emb,
        run_config=RunConfig(max_workers=4, timeout=90),
        raise_exceptions=False,
    )
    df = scores.to_pandas()

    return {
        "pipeline": name,
        "faithfulness": round(float(df["faithfulness"].dropna().mean()), 4),
        "answer_relevancy": round(float(df["answer_relevancy"].dropna().mean()), 4),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
    }


def main() -> None:
    # Use in-memory Qdrant so the benchmark never locks or conflicts with a running uvicorn server
    ingest_mod._qdrant_client = QdrantClient(":memory:")

    pdf_path = BASE_DIR / "eval" / "benchmark_corpus.pdf"
    dataset_path = BASE_DIR / "eval" / "sample_dataset.json"

    print(f"Indexing {pdf_path.name} into isolated eval session '{EVAL_CONVERSATION_ID}'...")
    clear_conversation_chunks(EVAL_CONVERSATION_ID)
    chunks_count = index_file_for_conversation(
        file_path=pdf_path,
        conversation_id=EVAL_CONVERSATION_ID,
        doc_id="benchmark_pdf",
    )
    print(f"Indexed {chunks_count} chunks.")

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))[:15]

    try:
        results = [
            evaluate_pipeline("1. Naive Dense RAG", run_naive_rag, dataset),
            evaluate_pipeline("2. Hybrid + Reranker", run_hybrid_rag, dataset),
            evaluate_pipeline("3. Full Self-Correcting CRAG", run_full_crag, dataset),
        ]
    finally:
        clear_conversation_chunks(EVAL_CONVERSATION_ID)

    lines = [
        "# Ablation Benchmark Results (30-Query Technical Corpus)",
        "",
        "| Pipeline | Faithfulness | Answer Relevancy | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['pipeline']} | {r['faithfulness']} | {r['answer_relevancy']} | {r['avg_latency_ms']} |"
        )

    out_path = BASE_DIR / "eval" / "results_summary.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
