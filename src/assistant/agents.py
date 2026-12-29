"""The agents. Each is a small, single-responsibility node function.

Production ran six specialised agents; this rebuild keeps the same division
of labour with four nodes plus a human gate:

  router -> retriever -> responder -> validator -> [human gate] -> finalise

Routing and validation are deterministic code, not LLM calls. That was a
deliberate production lesson: the parts that decide *whether* an answer may
ship should be testable, not sampled.
"""
from __future__ import annotations

from .llm import LLM
from .retrieval import TfidfIndex
from .state import AssistantState
from .telemetry import Telemetry

_BILLING = {"bill", "billing", "charge", "payment", "invoice", "cost", "price", "claim"}
_BENEFITS = {"benefit", "benefits", "coverage", "covered", "plan", "deductible",
             "copay", "eligibility", "enroll", "network"}
# Topics that must never be answered without a person looking first.
_SENSITIVE = {"appeal", "denied", "denial", "complaint", "legal", "fraud"}

CONFIDENCE_THRESHOLD = 0.25


def make_router(telemetry: Telemetry):
    def router(state: AssistantState) -> dict:
        words = set(state["question"].lower().replace("?", " ").split())
        if words & _BILLING:
            intent = "billing"
        elif words & _BENEFITS:
            intent = "benefits"
        else:
            intent = "general"
        telemetry.emit("router.classified", intent=intent)
        return {"intent": intent, "events": [f"router:{intent}"]}
    return router


def make_retriever(index: TfidfIndex, telemetry: Telemetry):
    def retriever(state: AssistantState) -> dict:
        citations = index.search(state["question"], k=3)
        telemetry.emit("retriever.searched", hits=len(citations),
                       top_score=citations[0]["score"] if citations else 0.0)
        return {"citations": citations,
                "events": [f"retriever:{len(citations)}_hits"]}
    return retriever


def make_responder(llm: LLM, telemetry: Telemetry):
    def responder(state: AssistantState) -> dict:
        context = "\n".join(f"- {c['snippet']}" for c in state.get("citations", []))
        answer = llm.complete(
            system="Answer only from the context. Cite sources. Be concise and empathetic.",
            user=f"CONTEXT:\n{context}\nQUESTION: {state['question']}",
        )
        telemetry.emit("responder.drafted", chars=len(answer))
        return {"draft_answer": answer, "events": ["responder:drafted"]}
    return responder


def make_validator(telemetry: Telemetry):
    """Decides whether the draft may ship or must pause for a human."""

    def validator(state: AssistantState) -> dict:
        citations = state.get("citations", [])
        confidence = citations[0]["score"] if citations else 0.0
        words = set(state["question"].lower().replace("?", " ").split())
        reasons = []
        if not citations:
            reasons.append("no supporting documents retrieved")
        elif confidence < CONFIDENCE_THRESHOLD:
            reasons.append(f"low retrieval confidence ({confidence:.2f})")
        if words & _SENSITIVE:
            reasons.append("sensitive topic requires human review")
        needs_review = bool(reasons)
        telemetry.emit("validator.checked", confidence=confidence,
                       needs_review=needs_review)
        return {
            "confidence": confidence,
            "needs_human_review": needs_review,
            "review_reason": "; ".join(reasons),
            "events": [f"validator:{'review' if needs_review else 'pass'}"],
        }
    return validator


def finalise(state: AssistantState) -> dict:
    decision = state.get("human_decision", "approved")
    if decision == "rejected":
        return {"status": "rejected",
                "final_answer": "A specialist will follow up on your question.",
                "events": ["finalise:rejected"]}
    answer = state.get("final_answer") or state.get("draft_answer", "")
    sources = ", ".join(c["title"] for c in state.get("citations", []))
    if sources:
        answer = f"{answer}\n\nSources: {sources}"
    return {"status": "answered", "final_answer": answer,
            "events": ["finalise:answered"]}
