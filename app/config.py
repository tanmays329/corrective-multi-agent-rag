"""Central configuration and LLM factory for the Corrective Multi-Agent RAG system."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider
    llm_provider: Literal["gemini", "groq", "ollama"] = "gemini"
    google_api_key: str = ""
    groq_api_key: str = ""

    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434"

    # Web Search Fallback
    web_search_provider: Literal["duckduckgo", "tavily"] = "duckduckgo"
    tavily_api_key: str = ""

    # Retrieval & Vector Store
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    qdrant_path: str = str(BASE_DIR / "data" / "qdrant_db")
    bm25_path: str = str(BASE_DIR / "data" / "bm25_index.pkl")
    collection_name: str = "research_docs"

    # Agentic Loop Parameters
    max_retries: int = 2
    top_k_retrieval: int = 15
    top_k_rerank: int = 5
    relevance_threshold: float = 0.6


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def get_llm(temperature: float = 0.0, provider_override: str | None = None) -> BaseChatModel:
    """Instantiate the configured chat model (supports runtime provider override)."""
    settings = get_settings()
    provider = provider_override or settings.llm_provider

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=temperature,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=temperature,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
