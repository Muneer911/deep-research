"""Command-line entry point: python -m deep_research "your topic"."""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

from dotenv import load_dotenv


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "report"


async def run(topic: str, settings, out_dir: Path) -> Path:
    from .graph import build_graph

    graph = build_graph(settings)
    print(f"Researching: {topic}")
    print(f"  model={settings.model} writer={settings.writer_model} "
          f"search={settings.resolved_search_backend()} "
          f"breadth={settings.max_sub_questions} depth={settings.max_iterations}\n")

    report = ""
    async for update in graph.astream({"topic": topic, "notes": []}, stream_mode="updates"):
        for node, data in update.items():
            data = data or {}
            if node == "plan":
                print("Plan:")
                for sq in data.get("sub_questions", []):
                    print(f"  - {sq.question}")
            elif node == "research":
                for n in data.get("notes", []):
                    print(f"  [done] {n['question']}  ({len(n['sources'])} sources)")
            elif node == "reflect":
                follow = data.get("sub_questions", [])
                if follow:
                    print(f"\nRound {data.get('iteration')}: following up on gaps:")
                    for sq in follow:
                        print(f"  - {sq.question}")
                else:
                    print("\nResearch complete. Writing report...")
            elif node == "write_report":
                report = data.get("report", "")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_slug(topic)}.md"
    path.write_text(report, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()

    from .config import Settings

    p = argparse.ArgumentParser(description="LangChain/LangGraph deep research agent")
    p.add_argument("topic", nargs="*", help="Research question (prompted if omitted)")
    p.add_argument("--model", help="Model for planning/research, e.g. openai:gpt-5-mini")
    p.add_argument("--writer-model", help="Model for the final report")
    p.add_argument("--search", choices=["auto", "tavily", "duckduckgo"])
    p.add_argument("--breadth", type=int, help="Sub-questions per round (default 4)")
    p.add_argument("--depth", type=int, help="Max research rounds (default 2)")
    p.add_argument("--out", default="reports", help="Output directory (default: reports)")
    args = p.parse_args(argv)

    topic = " ".join(args.topic).strip() or input("What should I research? ").strip()
    if not topic:
        p.error("a topic is required")

    s = Settings()
    if args.model:
        s.model = args.model
    if args.writer_model:
        s.writer_model = args.writer_model
    if args.search:
        s.search_backend = args.search
    if args.breadth:
        s.max_sub_questions = args.breadth
    if args.depth:
        s.max_iterations = args.depth

    path = asyncio.run(run(topic, s, Path(args.out)))
    print(f"\nReport saved to {path.resolve()}")


if __name__ == "__main__":
    main()
