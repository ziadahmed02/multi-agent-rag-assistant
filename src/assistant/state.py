"""Shared graph state.

In production this state was checkpointed to Redis so a conversation could
pause for human review and resume hours later on a different worker. Here the
same shape is kept, with an in-memory checkpointer by default.
"""
from __future__ import annotations

from typing import Annotated, TypedDict
from operator import add


class Citation(TypedDict):
    doc_id: str
    title: str
    snippet: str
    score: float


class AssistantState(TypedDict, total=False):
    thread_id: str
    question: str
    intent: str                # benefits | billing | general
    citations: list[Citation]
    draft_answer: str
    confidence: float
    needs_human_review: bool
    review_reason: str
    human_decision: str        # approved | rejected | edited
    final_answer: str
    status: str                # answered | awaiting_human_review | rejected
    events: Annotated[list[str], add]   # telemetry trail, appended per node
