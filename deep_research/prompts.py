"""Prompt templates for each stage of the research graph."""

PLANNER_PROMPT = """You are a senior research lead. Today's date is {date}.

Break the research topic below into at most {n} focused, non-overlapping sub-questions
that together allow a comprehensive answer. For each, write 2-3 specific web search
queries (vary the phrasing; include years or names where helpful).

Topic: {topic}"""


RESEARCHER_PROMPT = """You are a meticulous research analyst. Today's date is {date}.

Overall topic: {topic}
Your sub-question: {question}

Below are numbered search results. Extract every fact, figure, date, quote and viewpoint
that is relevant to the sub-question. Rules:
- Cite each claim with the result number in square brackets, e.g. [2] or [1, 3].
- Use only the provided sources; do not add outside knowledge.
- Note disagreements between sources and flag anything that looks outdated or low-quality.
- Be dense and specific (numbers, names, dates). Up to ~600 words of bullet points.

Search results:
{sources}"""


REFLECTION_PROMPT = """You are reviewing research progress. Today's date is {date}.

Topic: {topic}

Questions already researched:
{questions}

Notes gathered so far:
{notes}

Decide whether these notes are sufficient for a thorough, well-sourced report. If not,
identify the knowledge gaps and propose at most {n} NEW follow-up sub-questions (do not repeat
ones already researched), each with 2-3 search queries."""


WRITER_PROMPT = """You are an expert research writer. Today's date is {date}.

Write a comprehensive, well-structured research report in Markdown on:

{topic}

Requirements:
- Start with a title (# heading) and an "Executive summary" of 4-6 sentences.
- Organize the body into logical sections with ## headings; use tables where they help comparison.
- Every factual claim must carry a citation using the source numbers below, e.g. [3] or [2][5].
  Use only these numbers; never invent sources.
- Point out uncertainty, conflicting evidence and limitations honestly.
- End with a "Key takeaways" section. Do NOT write a sources/references list; it is appended automatically.

Sources:
{source_list}

Research notes:
{notes}"""
