"""Web search backends: Tavily (API key) or DuckDuckGo + page scraping (free)."""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from typing import Awaitable, Callable

import httpx
from bs4 import BeautifulSoup

from .config import Settings

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)


@dataclass
class SearchResult:
    title: str
    url: str
    content: str


SearchFn = Callable[[str], Awaitable[list[SearchResult]]]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


async def fetch_page_text(client: httpx.AsyncClient, url: str) -> str:
    """Download a page and return its readable text ('' on failure)."""
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        if "html" not in resp.headers.get("content-type", ""):
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
            tag.decompose()
        main = soup.find("article") or soup.find("main") or soup.body or soup
        return _clean(main.get_text(" "))
    except Exception:
        return ""


def make_tavily_search(settings: Settings) -> SearchFn:
    from tavily import AsyncTavilyClient

    client = AsyncTavilyClient(api_key=os.environ["TAVILY_API_KEY"])

    async def search(query: str) -> list[SearchResult]:
        resp = await client.search(
            query=query,
            max_results=settings.results_per_query,
            search_depth="advanced",
            include_raw_content=True,
        )
        return [
            SearchResult(
                title=r.get("title") or r["url"],
                url=r["url"],
                content=_clean(r.get("raw_content") or r.get("content") or ""),
            )
            for r in resp.get("results", [])
        ]

    return search


def make_duckduckgo_search(settings: Settings) -> SearchFn:
    try:
        from ddgs import DDGS
    except ImportError:  # older package name
        from duckduckgo_search import DDGS

    def _text_search(query: str) -> list[dict]:
        return list(DDGS().text(query, max_results=settings.results_per_query) or [])

    async def search(query: str) -> list[SearchResult]:
        try:
            hits = await asyncio.to_thread(_text_search, query)
        except Exception:
            return []
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT}, timeout=15, follow_redirects=True
        ) as client:
            pages = await asyncio.gather(*(fetch_page_text(client, h["href"]) for h in hits))
        return [
            SearchResult(title=h.get("title") or h["href"], url=h["href"], content=page or h.get("body", ""))
            for h, page in zip(hits, pages)
        ]

    return search


def make_search(settings: Settings) -> SearchFn:
    backend = settings.resolved_search_backend()
    if backend == "tavily":
        return make_tavily_search(settings)
    if backend == "duckduckgo":
        return make_duckduckgo_search(settings)
    raise ValueError(f"Unknown search backend: {backend!r} (use tavily, duckduckgo or auto)")
