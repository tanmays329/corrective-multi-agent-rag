"""Graph state and structured-output schemas for the multi-agent CRAG workflow."""

from __future__ import annotations

from typing import TypedDict

from pydantic import BaseModel, Field

from app.retrieval.hybrid import RetrievedChunk


class QueryPlan(BaseModel):
    """Structured output for the Planner Agent."""

    sub_questions: list[str] = Field(
        description="1 to 4 atomic sub-questions needed to thoroughly answer the user query."
    )
    reasoning: str = Field(description="Brief explanation of how the query was decomposed.")


class ChunkGrade(BaseModel):
    """Relevance verdict for a single retrieved chunk."""

    chunk_index: int = Field(description="0-based index of the chunk being evaluated.")
    relevant: bool = Field(description="True if the chunk contains useful evidence for the query.")
    reason: str = Field(description="One-sentence justification.")


class BatchGrades(BaseModel):
    """Batch relevance grading output from the Critic Agent."""

    grades: list[ChunkGrade]


class RewrittenQuery(BaseModel):
    """Structured output for the Query Rewriter."""

    rewritten_query: str = Field(description="Improved search query optimized for hybrid retrieval.")


class HallucinationReport(BaseModel):
    """Structured output for the Hallucination & Faithfulness Guardrail."""

    is_grounded: bool = Field(
        description="True only if every factual claim in the draft answer is supported by the context."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="List of claims in the draft answer not supported by the retrieved context.",
    )
    corrected_answer: str = Field(
        default="",
        description="If not grounded, a revised answer that removes or qualifies unsupported claims; empty if grounded.",
    )


class GraphState(TypedDict):
    """Shared state passed across LangGraph nodes."""

    conversation_id: str
    local_only: bool
    provider_override: str | None
    original_query: str
    sub_questions: list[str]
    active_query: str
    retrieved_chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    relevance_ratio: float
    web_search_used: bool
    draft_answer: str
    final_answer: str
    is_grounded: bool
    unsupported_claims: list[str]
    retry_count: int
    guardrail_retries: int
    trace: list[str]
