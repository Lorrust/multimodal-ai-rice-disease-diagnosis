import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _get_bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    default_ai_provider: str = os.getenv("DEFAULT_AI_PROVIDER", "openai")

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1")

    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")

    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash")

    benchmark_api_base_url: str = os.getenv("BENCHMARK_API_BASE_URL", "http://127.0.0.1:8000")
    benchmark_concurrency: int = int(os.getenv("BENCHMARK_CONCURRENCY", "5"))
    benchmark_sample_size: int = int(os.getenv("BENCHMARK_SAMPLE_SIZE", "500"))
    benchmark_use_asgi_transport: bool = _get_bool_env("BENCHMARK_USE_ASGI_TRANSPORT", True)

    rag_default_results: int = int(os.getenv("RAG_DEFAULT_RESULTS", "5"))
    rag_max_context_chunks: int = int(os.getenv("RAG_MAX_CONTEXT_CHUNKS", "3"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
