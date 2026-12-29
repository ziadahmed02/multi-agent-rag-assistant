"""LLM interface.

Agents depend on this protocol, never on a vendor SDK directly. Production
ran on Azure OpenAI; ``MockLLM`` is a deterministic stand-in so tests and the
demo run offline and reproducibly. Implement ``complete`` against any
provider to go live.
"""
from __future__ import annotations

from typing import Protocol


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class MockLLM:
    """Deterministic extractive 'LLM': grounds its answer in the context it
    is given instead of inventing facts — the behaviour the validator checks."""

    def complete(self, system: str, user: str) -> str:
        context = user.split("CONTEXT:\n", 1)[-1].split("\nQUESTION:", 1)[0]
        lines = [ln.strip("- ").strip() for ln in context.splitlines() if ln.strip()]
        if not lines:
            return "I don't have information on that in the available documents."
        return " ".join(lines[:2])
