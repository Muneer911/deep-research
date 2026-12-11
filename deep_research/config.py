"""Runtime settings, read from environment variables with CLI overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    # Any LangChain `init_chat_model` string works, e.g. "openai:gpt-5" or "ollama:llama3".
    model: str = field(default_factory=lambda: os.environ.get("DR_MODEL", "openai:gpt-5-mini"))
    writer_model: str = field(
        default_factory=lambda: os.environ.get("DR_WRITER_MODEL", "openai:gpt-5")
    )
    # "auto" -> Tavily if TAVILY_API_KEY is set, otherwise DuckDuckGo.
    search_backend: str = field(default_factory=lambda: os.environ.get("DR_SEARCH", "auto"))

    max_sub_questions: int = field(default_factory=lambda: _env_int("DR_BREADTH", 4))
    max_iterations: int = field(default_factory=lambda: _env_int("DR_DEPTH", 2))
    queries_per_question: int = 2
    results_per_query: int = 4
    max_sources_per_question: int = 6
    max_chars_per_source: int = 6000

    def resolved_search_backend(self) -> str:
        if self.search_backend != "auto":
            return self.search_backend
        return "tavily" if os.environ.get("TAVILY_API_KEY") else "duckduckgo"
