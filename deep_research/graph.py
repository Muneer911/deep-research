"""The deep-research LangGraph workflow.

    START -> plan -> research (parallel, one per sub-question) -> reflect
                         ^                                          |
                         +------------ follow-up questions ---------+
                                                                    |
                                                         write_report -> END
"""

from __future__ import annotations

import asyncio
import re
from datetime import date

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import prompts
from .config import Settings
from .search import SearchResult, make_search
from .state import Note, Reflection, ResearchPlan, ResearchState, SubQuestionState

SRC_MARKER = re.compile(r"\[\[src:(.+?)\]\]")
LOCAL_CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def _text(msg: BaseMessage) -> str:
    """Plain text of a chat message whose content may be a list of blocks."""
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


def _localize_citations(text: str, urls: list[str]) -> str:
    """Turn the researcher's [1, 3] citations into URL markers that survive merging."""

    def repl(m: re.Match) -> str:
        out = []
        for num in re.split(r"[,;]", m.group(1)):
            i = int(num) - 1
            if 0 <= i < len(urls):
                out.append(f"[[src:{urls[i]}]]")
        return "".join(out) or m.group(0)

    return LOCAL_CITE.sub(repl, text)


def build_graph(settings: Settings | None = None):
    settings = settings or Settings()
    # No max_tokens cap: reasoning models (e.g. GPT-5) count hidden reasoning tokens against it.
    llm = init_chat_model(settings.model)
    writer = init_chat_model(settings.writer_model)
    search = make_search(settings)
    today = date.today().isoformat()

    # ---------------------------------------------------------------- plan
    async def plan(state: ResearchState) -> dict:
        prompt = prompts.PLANNER_PROMPT.format(
            date=today, n=settings.max_sub_questions, topic=state["topic"]
        )
        result: ResearchPlan = await llm.with_structured_output(ResearchPlan).ainvoke(
            [HumanMessage(prompt)]
        )
        return {"sub_questions": result.sub_questions[: settings.max_sub_questions], "iteration": 1}

    def fan_out(state: ResearchState) -> list[Send]:
        return [
            Send("research", {"topic": state["topic"], "sub_question": sq})
            for sq in state.get("sub_questions", [])
        ]

    # ------------------------------------------------------------ research
    async def research(state: SubQuestionState) -> dict:
        sq = state["sub_question"]
        queries = sq.search_queries[: settings.queries_per_question] or [sq.question]
        batches = await asyncio.gather(*(search(q) for q in queries), return_exceptions=True)

        seen: set[str] = set()
        results: list[SearchResult] = []
        for batch in batches:
            if isinstance(batch, BaseException):
                continue
            for r in batch:
                if r.url not in seen and r.content:
                    seen.add(r.url)
                    results.append(r)
        results = results[: settings.max_sources_per_question]

        if not results:
            return {"notes": [Note(question=sq.question, findings="No usable sources found.", sources=[])]}

        sources_text = "\n\n".join(
            f"[{i}] {r.title}\nURL: {r.url}\n{r.content[: settings.max_chars_per_source]}"
            for i, r in enumerate(results, 1)
        )
        prompt = prompts.RESEARCHER_PROMPT.format(
            date=today, topic=state["topic"], question=sq.question, sources=sources_text
        )
        try:
            findings = _text(await llm.ainvoke([HumanMessage(prompt)]))
        except Exception as e:  # one failed branch shouldn't sink the whole run
            findings = f"Summarization failed: {e}"

        urls = [r.url for r in results]
        return {
            "notes": [
                Note(
                    question=sq.question,
                    findings=_localize_citations(findings, urls),
                    sources=[{"url": r.url, "title": r.title} for r in results],
                )
            ]
        }

    # ------------------------------------------------------------- reflect
    async def reflect(state: ResearchState) -> dict:
        if state["iteration"] >= settings.max_iterations:
            return {"sub_questions": []}

        notes = state.get("notes", [])
        prompt = prompts.REFLECTION_PROMPT.format(
            date=today,
            topic=state["topic"],
            n=settings.max_sub_questions,
            questions="\n".join(f"- {n['question']}" for n in notes),
            notes="\n\n".join(f"### {n['question']}\n{SRC_MARKER.sub('', n['findings'])}" for n in notes),
        )
        result: Reflection = await llm.with_structured_output(Reflection).ainvoke([HumanMessage(prompt)])
        if result.is_sufficient or not result.follow_up_questions:
            return {"sub_questions": []}
        return {
            "sub_questions": result.follow_up_questions[: settings.max_sub_questions],
            "iteration": state["iteration"] + 1,
        }

    def after_reflect(state: ResearchState):
        return fan_out(state) if state.get("sub_questions") else "write_report"

    # -------------------------------------------------------- write_report
    async def write_report(state: ResearchState) -> dict:
        notes = state.get("notes", [])
        titles: dict[str, str] = {}
        for n in notes:
            for s in n["sources"]:
                titles.setdefault(s["url"], s["title"])

        # Global, stable numbering in order of first citation.
        number: dict[str, int] = {}

        def to_global(m: re.Match) -> str:
            url = m.group(1)
            number.setdefault(url, len(number) + 1)
            return f"[{number[url]}]"

        notes_text = "\n\n".join(
            f"### {n['question']}\n{SRC_MARKER.sub(to_global, n['findings'])}" for n in notes
        )
        source_list = "\n".join(f"[{i}] {titles.get(u, u)} - {u}" for u, i in number.items())

        prompt = prompts.WRITER_PROMPT.format(
            date=today, topic=state["topic"], source_list=source_list, notes=notes_text
        )
        body = _text(await writer.ainvoke([HumanMessage(prompt)])).strip()

        cited = {int(x) for x in re.findall(r"\[(\d+)\]", body)}
        refs = [f"{i}. [{titles.get(u, u)}]({u})" for u, i in number.items() if i in cited]
        report = body + ("\n\n## Sources\n\n" + "\n".join(refs) if refs else "")
        return {"report": report}

    # --------------------------------------------------------------- wire
    g = StateGraph(ResearchState)
    g.add_node("plan", plan)
    g.add_node("research", research)
    g.add_node("reflect", reflect)
    g.add_node("write_report", write_report)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out, ["research"])
    g.add_edge("research", "reflect")
    g.add_conditional_edges("reflect", after_reflect, ["research", "write_report"])
    g.add_edge("write_report", END)
    return g.compile()
