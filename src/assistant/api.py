"""FastAPI service.

    uvicorn assistant.api:app --app-dir src --reload

Endpoints:
    GET  /health
    POST /chat                 {thread_id, question}
    POST /chat/{thread_id}/resume   {decision, edited_answer?}
    GET  /telemetry
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .graph import Assistant

app = FastAPI(title="Multi-Agent RAG Assistant",
              description="Clean-room rebuild of a production multi-agent "
                          "member-benefits assistant architecture.")
assistant = Assistant()


class ChatRequest(BaseModel):
    thread_id: str
    question: str


class ResumeRequest(BaseModel):
    decision: str  # approved | rejected | edited
    edited_answer: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    return assistant.ask(req.thread_id, req.question)


@app.post("/chat/{thread_id}/resume")
def resume(thread_id: str, req: ResumeRequest) -> dict:
    return assistant.resume(thread_id, req.decision, req.edited_answer)


@app.get("/telemetry")
def telemetry() -> dict:
    return assistant.telemetry.summary()
