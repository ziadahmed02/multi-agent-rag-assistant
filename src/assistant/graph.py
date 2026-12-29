"""Graph assembly with human-in-the-loop pause/resume.

The human gate uses LangGraph's ``interrupt``: when the validator flags an
answer, execution pauses and the full state is checkpointed. A reviewer can
approve, edit, or reject later — minutes or days later — and the graph
resumes exactly where it stopped via ``Command(resume=...)``.
"""
from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agents import (finalise, make_responder, make_retriever, make_router,
                     make_validator)
from .llm import LLM, MockLLM
from .retrieval import TfidfIndex, load_sample_corpus
from .state import AssistantState
from .store import make_store
from .telemetry import Telemetry

SAMPLE_DOCS = Path(__file__).resolve().parents[2] / "data" / "sample_docs"


def _human_gate(state: AssistantState) -> dict:
    decision = interrupt({
        "reason": state.get("review_reason", ""),
        "draft_answer": state.get("draft_answer", ""),
        "citations": state.get("citations", []),
        "instructions": "Resume with {'decision': 'approved'|'rejected'|'edited', "
                        "'edited_answer': '...'}",
    })
    if isinstance(decision, str):
        decision = {"decision": decision}
    out = {"human_decision": decision.get("decision", "approved"),
           "events": [f"human_gate:{decision.get('decision', 'approved')}"]}
    if decision.get("edited_answer"):
        out["final_answer"] = decision["edited_answer"]
    return out


def _route_after_validation(state: AssistantState) -> str:
    return "human_gate" if state.get("needs_human_review") else "finalise"


def build_graph(index: TfidfIndex | None = None, llm: LLM | None = None,
                telemetry: Telemetry | None = None):
    index = index or load_sample_corpus(SAMPLE_DOCS)
    llm = llm or MockLLM()
    telemetry = telemetry or Telemetry()

    graph = StateGraph(AssistantState)
    graph.add_node("router", make_router(telemetry))
    graph.add_node("retriever", make_retriever(index, telemetry))
    graph.add_node("responder", make_responder(llm, telemetry))
    graph.add_node("validator", make_validator(telemetry))
    graph.add_node("human_gate", _human_gate)
    graph.add_node("finalise", finalise)

    graph.add_edge(START, "router")
    graph.add_edge("router", "retriever")
    graph.add_edge("retriever", "responder")
    graph.add_edge("responder", "validator")
    graph.add_conditional_edges("validator", _route_after_validation,
                                {"human_gate": "human_gate", "finalise": "finalise"})
    graph.add_edge("human_gate", "finalise")
    graph.add_edge("finalise", END)
    return graph.compile(checkpointer=MemorySaver())


class Assistant:
    """Thin service facade used by the API and the demo."""

    def __init__(self, index=None, llm=None):
        self.telemetry = Telemetry()
        self.graph = build_graph(index=index, llm=llm, telemetry=self.telemetry)
        self.store = make_store()

    def ask(self, thread_id: str, question: str) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke(
            {"thread_id": thread_id, "question": question}, config)
        return self._present(thread_id, result)

    def resume(self, thread_id: str, decision: str,
               edited_answer: str | None = None) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        payload = {"decision": decision}
        if edited_answer:
            payload["edited_answer"] = edited_answer
        result = self.graph.invoke(Command(resume=payload), config)
        return self._present(thread_id, result)

    def _present(self, thread_id: str, result: dict) -> dict:
        interrupts = result.get("__interrupt__") or []
        if interrupts:
            payload = interrupts[0].value
            out = {"thread_id": thread_id, "status": "awaiting_human_review",
                   "review_reason": payload.get("reason", ""),
                   "draft_answer": payload.get("draft_answer", ""),
                   "citations": payload.get("citations", [])}
        else:
            out = {"thread_id": thread_id,
                   "status": result.get("status", "answered"),
                   "intent": result.get("intent"),
                   "answer": result.get("final_answer", ""),
                   "confidence": result.get("confidence"),
                   "citations": result.get("citations", []),
                   "events": result.get("events", [])}
        self.store.save(thread_id, out)
        return out
