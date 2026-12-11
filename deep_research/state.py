"""Graph state and structured-output schemas."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


class SubQuestion(BaseModel):
    question: str = Field(description="A focused question that helps answer the overall topic.")
    search_queries: list[str] = Field(
        description="2-3 diverse, specific web search queries for this question."
    )


class ResearchPlan(BaseModel):
    sub_questions: list[SubQuestion] = Field(
        description="Non-overlapping sub-questions that together cover the topic."
    )


class Reflection(BaseModel):
    is_sufficient: bool = Field(
        description="True if the notes are enough to write a thorough, well-sourced report."
    )
    knowledge_gaps: str = Field(description="What is missing, contradictory, or weakly sourced.")
    follow_up_questions: list[SubQuestion] = Field(
        description="New sub-questions that close the gaps. Empty if sufficient.",
    )


class Source(TypedDict):
    url: str
    title: str


class Note(TypedDict):
    question: str
    findings: str  # citations embedded as [[src:URL]] markers
    sources: list[Source]


class ResearchState(TypedDict, total=False):
    topic: str
    sub_questions: list[SubQuestion]  # the batch to research next
    notes: Annotated[list[Note], operator.add]  # accumulated across parallel branches
    iteration: int
    report: str


class SubQuestionState(TypedDict):
    topic: str
    sub_question: SubQuestion
