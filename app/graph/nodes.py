"""Agent nodes for the Self-Correcting Multi-Agent Research & Fact-Checking System."""

from __future__ import annotations

import hashlib

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_llm, get_settings
from app.graph.state import (
    BatchGrades,
    GraphState,
    HallucinationReport,
    QueryPlan,
    RewrittenQuery,
)
from app.retrieval.hybrid import RetrievedChunk, hybrid_retrieve


def _format_chunks(chunks: list[RetrievedChunk]) -> str:
    lines: list[str] = []
    for idx, c in enumerate(chunks):
        lines.append(f"[{idx}] (Source: {c.source}, p.{c.page}, method={c.retrieval_method})\n{c.text}")
    return "\n\n".join(lines)


def _extract_text(content: object) -> str:
    """Extract plain text from string or LangChain/Gemini list-of-blocks content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def planner_node(state: GraphState) -> dict:
    """Decompose complex queries into 1–4 atomic sub-questions."""
    llm = get_llm(temperature=0.0, provider_override=state.get("provider_override")).with_structured_output(QueryPlan)
    plan: QueryPlan = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a Research Planner Agent. Break the user's question into 1 to 4 atomic, "
                    "self-contained sub-questions for retrieval. If the question is already simple and atomic, "
                    "return just 1 sub-question."
                )
            ),
            HumanMessage(content=state["original_query"]),
        ]
    )
    sub_qs = plan.sub_questions or [state["original_query"]]
    return {
        "sub_questions": sub_qs,
        "active_query": state["original_query"],
        "trace": state.get("trace", []) + [f"Planner: decomposed into {len(sub_qs)} sub-question(s): {sub_qs}"],
    }


def retriever_node(state: GraphState) -> dict:
    """Run hybrid retrieval (Dense + BM25 + RRF + Reranker) scoped to conversation_id."""
    queries = state["sub_questions"] if state.get("retry_count", 0) == 0 else [state["active_query"]]
    conversation_id = state["conversation_id"]
    seen_ids: set[str] = set()
    merged: list[RetrievedChunk] = []

    for q in queries:
        for chunk in hybrid_retrieve(q, conversation_id=conversation_id, use_reranker=True):
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                merged.append(chunk)

    # Keep top chunks sorted by reranker score
    merged.sort(key=lambda c: c.score, reverse=True)
    top_chunks = merged[: get_settings().top_k_rerank]

    return {
        "retrieved_chunks": top_chunks,
        "trace": state.get("trace", []) + [f"Retriever: fetched {len(top_chunks)} unique reranked chunks."],
    }


def grader_node(state: GraphState) -> dict:
    """Critic Agent: grade each retrieved chunk for relevance to the query."""
    chunks = state.get("retrieved_chunks", [])
    if not chunks:
        return {
            "relevant_chunks": [],
            "relevance_ratio": 0.0,
            "trace": state.get("trace", []) + ["Grader: 0 chunks to grade -> relevance_ratio=0.00"],
        }

    llm = get_llm(temperature=0.0, provider_override=state.get("provider_override")).with_structured_output(BatchGrades)
    formatted = _format_chunks(chunks)
    result: BatchGrades = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a strict Relevance Critic Agent. Evaluate each numbered chunk against the user query. "
                    "Mark relevant=True ONLY if the chunk contains concrete facts, definitions, or evidence useful "
                    "for answering the query."
                )
            ),
            HumanMessage(content=f"User Query: {state['original_query']}\n\nChunks:\n{formatted}"),
        ]
    )

    relevant_indices = {g.chunk_index for g in result.grades if g.relevant}
    relevant_chunks = [c for idx, c in enumerate(chunks) if idx in relevant_indices]
    ratio = len(relevant_chunks) / len(chunks)

    return {
        "relevant_chunks": relevant_chunks,
        "relevance_ratio": ratio,
        "trace": state.get("trace", [])
        + [f"Grader: {len(relevant_chunks)}/{len(chunks)} chunks relevant (ratio={ratio:.2f})."],
    }


def rewriter_node(state: GraphState) -> dict:
    """Rewrite the query to improve retrieval recall on retry."""
    llm = get_llm(temperature=0.0, provider_override=state.get("provider_override")).with_structured_output(RewrittenQuery)
    rewritten: RewrittenQuery = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a Query Rewriter. The previous retrieval returned insufficient relevant evidence. "
                    "Rewrite the query using clearer keywords, synonyms, or expanded acronyms for search."
                )
            ),
            HumanMessage(content=f"Original Query: {state['original_query']}\nPrevious Query: {state['active_query']}"),
        ]
    )
    next_retry = state.get("retry_count", 0) + 1
    return {
        "active_query": rewritten.rewritten_query,
        "retry_count": next_retry,
        "trace": state.get("trace", [])
        + [f"Rewriter (retry {next_retry}): '{rewritten.rewritten_query}'"],
    }


def web_search_node(state: GraphState) -> dict:
    """Fallback to live web search when local documents lack sufficient evidence."""
    settings = get_settings()
    query = state["original_query"] or state["active_query"]
    web_chunks: list[RetrievedChunk] = []

    if settings.web_search_provider == "tavily" and settings.tavily_api_key:
        from tavily import TavilyClient

        tavily = TavilyClient(api_key=settings.tavily_api_key)
        resp = tavily.search(query=query, max_results=4)
        for item in resp.get("results", []):
            content = item.get("content", "").strip()
            if not content:
                continue
            cid = hashlib.md5(f"web:{item.get('url','')}:{content[:40]}".encode()).hexdigest()
            web_chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=content,
                    source=item.get("url", "web"),
                    page=1,
                    score=float(item.get("score", 0.5)),
                    retrieval_method="web_tavily",
                )
            )
    else:
        # Try Wikipedia summary/search first for clean factual definitions, then DuckDuckGo
        try:
            import requests

            wiki_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": 2,
                },
                headers={"User-Agent": "CorrectiveRAG/1.0"},
                timeout=8,
            )
            if wiki_resp.ok:
                for hit in wiki_resp.json().get("query", {}).get("search", []):
                    title = hit.get("title", "")
                    if not title:
                        continue
                    summary_resp = requests.get(
                        f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}",
                        headers={"User-Agent": "CorrectiveRAG/1.0"},
                        timeout=8,
                    )
                    if summary_resp.ok:
                        extract = summary_resp.json().get("extract", "").strip()
                        page_url = (
                            summary_resp.json()
                            .get("content_urls", {})
                            .get("desktop", {})
                            .get("page", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}")
                        )
                        if extract:
                            cid = hashlib.md5(f"wiki:{page_url}:{extract[:40]}".encode()).hexdigest()
                            web_chunks.append(
                                RetrievedChunk(
                                    chunk_id=cid,
                                    text=extract,
                                    source=page_url,
                                    page=1,
                                    score=0.75,
                                    retrieval_method="web_wikipedia",
                                )
                            )
        except Exception:
            pass

        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=3))
            for item in results:
                body = item.get("body", "").strip()
                if not body:
                    continue
                url = item.get("href", "duckduckgo")
                cid = hashlib.md5(f"web:{url}:{body[:40]}".encode()).hexdigest()
                web_chunks.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        text=body,
                        source=url,
                        page=1,
                        score=0.5,
                        retrieval_method="web_ddg",
                    )
                )
        except Exception:
            pass

    combined = list(state.get("relevant_chunks", [])) + web_chunks
    return {
        "relevant_chunks": combined,
        "web_search_used": True,
        "trace": state.get("trace", []) + [f"WebFallback: added {len(web_chunks)} web evidence snippet(s)."],
    }


def synthesizer_node(state: GraphState) -> dict:
    """Synthesize a cited answer strictly from verified relevant chunks."""
    chunks = state.get("relevant_chunks", [])
    if not chunks:
        msg = "I could not find sufficient verified evidence in the indexed documents or web search to answer this reliably."
        return {
            "draft_answer": msg,
            "final_answer": msg,
            "is_grounded": True,
            "unsupported_claims": [],
            "trace": state.get("trace", []) + ["Synthesizer: no evidence available; abstained safely."],
        }

    llm = get_llm(temperature=0.1, provider_override=state.get("provider_override"))
    context = _format_chunks(chunks)
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a precise Research Synthesizer. Answer the user's question using ONLY the provided "
                    "numbered context snippets. Cite every factual claim inline using [0], [1], etc. "
                    "If the context does not fully answer part of the question, state that clearly instead of guessing."
                )
            ),
            HumanMessage(content=f"Question: {state['original_query']}\n\nVerified Context:\n{context}"),
        ]
    )
    draft = _extract_text(response.content)
    return {
        "draft_answer": draft,
        "trace": state.get("trace", []) + ["Synthesizer: generated cited draft answer."],
    }


def hallucination_guardrail_node(state: GraphState) -> dict:
    """Verify every claim in draft_answer against relevant_chunks and self-correct if needed."""
    chunks = state.get("relevant_chunks", [])
    draft = state.get("draft_answer", "")
    if not chunks or not draft:
        return {
            "final_answer": draft,
            "is_grounded": True,
            "unsupported_claims": [],
            "trace": state.get("trace", []) + ["Guardrail: skipped (empty context or draft)."],
        }

    llm = get_llm(temperature=0.0, provider_override=state.get("provider_override")).with_structured_output(HallucinationReport)
    context = _format_chunks(chunks)
    report: HallucinationReport = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a Hallucination & Faithfulness Guardrail. Check every factual claim in the draft answer "
                    "against the verified context. If all claims are supported, set is_grounded=True. "
                    "If any claim is unsupported or extrapolated, set is_grounded=False, list the unsupported_claims, "
                    "and provide a corrected_answer that strictly adheres to the context."
                )
            ),
            HumanMessage(content=f"Verified Context:\n{context}\n\nDraft Answer:\n{draft}"),
        ]
    )

    final = draft if report.is_grounded or not report.corrected_answer.strip() else report.corrected_answer.strip()
    retries = state.get("guardrail_retries", 0) + (0 if report.is_grounded else 1)

    return {
        "final_answer": final,
        "is_grounded": report.is_grounded,
        "unsupported_claims": report.unsupported_claims,
        "guardrail_retries": retries,
        "trace": state.get("trace", [])
        + [
            f"Guardrail: grounded={report.is_grounded}, unsupported_claims={len(report.unsupported_claims)}."
        ],
    }
