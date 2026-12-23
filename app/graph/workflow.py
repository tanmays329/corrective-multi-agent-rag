"""LangGraph cyclic workflow definition for Self-Correcting Multi-Agent RAG."""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.graph.nodes import (
    grader_node,
    hallucination_guardrail_node,
    planner_node,
    retriever_node,
    rewriter_node,
    synthesizer_node,
    web_search_node,
)
from app.graph.state import GraphState


def route_after_grader(state: GraphState) -> str:
    """Route based on chunk relevance ratio, retry budget, and local_only privacy mode."""
    settings = get_settings()
    ratio = state.get("relevance_ratio", 0.0)
    retries = state.get("retry_count", 0)

    if ratio >= settings.relevance_threshold:
        return "synthesizer"
    if retries < settings.max_retries:
        return "rewriter"
    if state.get("local_only", True):
        return "synthesizer"
    return "web_search"


def route_after_guardrail(state: GraphState) -> str:
    """Finish if grounded or if guardrail correction already ran."""
    if state.get("is_grounded", True) or state.get("guardrail_retries", 0) >= 1:
        return END
    return "synthesizer"


@lru_cache(maxsize=1)
def get_compiled_workflow():
    """Build and compile the LangGraph StateGraph."""
    builder = StateGraph(GraphState)

    builder.add_node("planner", planner_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("grader", grader_node)
    builder.add_node("rewriter", rewriter_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("guardrail", hallucination_guardrail_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "retriever")
    builder.add_edge("retriever", "grader")

    builder.add_conditional_edges(
        "grader",
        route_after_grader,
        {
            "synthesizer": "synthesizer",
            "rewriter": "rewriter",
            "web_search": "web_search",
        },
    )

    builder.add_edge("rewriter", "retriever")
    builder.add_edge("web_search", "synthesizer")
    builder.add_edge("synthesizer", "guardrail")

    builder.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {
            "synthesizer": "synthesizer",
            END: END,
        },
    )

    return builder.compile()


def run_crag_query(
    query: str,
    conversation_id: str = "default",
    local_only: bool = True,
    provider_override: str | None = None,
) -> GraphState:
    """Execute the full corrective multi-agent RAG pipeline for a single query."""
    app = get_compiled_workflow()
    initial_state: GraphState = {
        "conversation_id": conversation_id,
        "local_only": local_only,
        "provider_override": provider_override,
        "original_query": query,
        "sub_questions": [],
        "active_query": query,
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "relevance_ratio": 0.0,
        "web_search_used": False,
        "draft_answer": "",
        "final_answer": "",
        "is_grounded": False,
        "unsupported_claims": [],
        "retry_count": 0,
        "guardrail_retries": 0,
        "trace": [],
    }
    return app.invoke(initial_state)
