"""Ablation benchmark comparing Naive RAG vs Hybrid+Rerank vs Full Self-Correcting Multi-Agent RAG."""

from __future__ import annotations

import json
import time
from pathlib import Path

from datasets import Dataset
from langchain_core.messages import HumanMessage, SystemMessage
from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness

from app.config import get_llm
from app.graph.workflow import run_crag_query
from app.retrieval.hybrid import _dense_search, hybrid_retrieve


def run_naive_rag(question: str) -> tuple[str, list[str], float]:
    """Baseline: dense retrieval only, no reranker, no CRAG, no guardrail."""
    t0 = time.perf_counter()
    chunks = _dense_search(question, top_k=5)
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
    return str(resp.content).strip(), contexts, latency


def run_hybrid_rag(question: str) -> tuple[str, list[str], float]:
    """Intermediate: Hybrid (Dense + BM25 + RRF) + Cross-Encoder Reranker, no CRAG."""
    t0 = time.perf_counter()
    chunks = hybrid_retrieve(question, use_reranker=True)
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
    return str(resp.content).strip(), contexts, latency


def run_full_crag(question: str) -> tuple[str, list[str], float]:
    """Full system: Planner + Hybrid+Rerank + Grader + Rewriter + WebFallback + Guardrail."""
    t0 = time.perf_counter()
    state = run_crag_query(question)
    contexts = [c.text for c in state.get("relevant_chunks", [])]
    latency = (time.perf_counter() - t0) * 1000
    return state.get("final_answer", ""), contexts, latency


def evaluate_pipeline(name: str, runner, dataset: list[dict]) -> dict:
    """Execute a pipeline on the dataset and compute RAGAS scores."""
    questions, answers, contexts_list, ground_truths, latencies = [], [], [], [], []

    for row in dataset:
        q = row["question"]
        ans, ctxs, lat = runner(q)
        questions.append(q)
        answers.append(ans)
        contexts_list.append(ctxs if ctxs else ["No context retrieved."])
        ground_truths.append(row.get("ground_truth", ""))
        latencies.append(lat)

    hf_ds = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts_list,
            "ground_truth": ground_truths,
        }
    )

    llm = get_llm(temperature=0.0)
    scores = evaluate(hf_ds, metrics=[faithfulness, answer_relevancy], llm=llm)
    df = scores.to_pandas()

    return {
        "pipeline": name,
        "faithfulness": round(float(df["faithfulness"].mean()), 4),
        "answer_relevancy": round(float(df["answer_relevancy"].mean()), 4),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
    }


def main() -> None:
    dataset_path = Path("eval/sample_dataset.json")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    results = [
        evaluate_pipeline("1. Naive Dense RAG", run_naive_rag, dataset),
        evaluate_pipeline("2. Hybrid + Reranker", run_hybrid_rag, dataset),
        evaluate_pipeline("3. Full Self-Correcting CRAG", run_full_crag, dataset),
    ]

    lines = [
        "# Ablation Benchmark Results",
        "",
        "| Pipeline | Faithfulness | Answer Relevancy | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['pipeline']} | {r['faithfulness']} | {r['answer_relevancy']} | {r['avg_latency_ms']} |"
        )

    out_path = Path("eval/results_summary.md")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
