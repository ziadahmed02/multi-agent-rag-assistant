import pytest
from fastapi.testclient import TestClient

from assistant import Assistant
from assistant.api import app
from assistant.retrieval import load_sample_corpus
from assistant.graph import SAMPLE_DOCS
from assistant.store import InMemoryStore, make_store


@pytest.fixture()
def assistant():
    return Assistant()


def test_retrieval_finds_deductible_doc():
    index = load_sample_corpus(SAMPLE_DOCS)
    hits = index.search("how does my deductible work")
    assert hits and hits[0]["doc_id"] == "deductible"
    assert hits[0]["score"] > 0


def test_benefits_question_answered_with_citations(assistant):
    out = assistant.ask("t1", "How does my deductible work before the plan pays?")
    assert out["status"] == "answered"
    assert out["intent"] == "benefits"
    assert out["citations"]
    assert "Sources:" in out["answer"]


def test_billing_intent_routing(assistant):
    out = assistant.ask("t2", "Why does my bill not match the explanation of benefits?")
    assert out["intent"] == "billing"


def test_sensitive_topic_pauses_for_human_then_resumes(assistant):
    out = assistant.ask("t3", "My claim was denied and I want to appeal the denial")
    assert out["status"] == "awaiting_human_review"
    assert "sensitive" in out["review_reason"]

    resumed = assistant.resume("t3", "approved")
    assert resumed["status"] == "answered"


def test_human_can_edit_answer(assistant):
    assistant.ask("t4", "I want to file a complaint about a denied claim")
    resumed = assistant.resume("t4", "edited", edited_answer="Reviewed answer.")
    assert resumed["status"] == "answered"
    assert resumed["answer"].startswith("Reviewed answer.")


def test_human_can_reject(assistant):
    assistant.ask("t5", "This denied claim feels like fraud, legal help please")
    resumed = assistant.resume("t5", "rejected")
    assert resumed["status"] == "rejected"


def test_unknown_topic_escalates_instead_of_hallucinating(assistant):
    out = assistant.ask("t6", "What is the airspeed of a swallow?")
    assert out["status"] == "awaiting_human_review"


def test_telemetry_records_node_events(assistant):
    assistant.ask("t7", "What is a copay for a primary care visit?")
    counters = assistant.telemetry.summary()["counters"]
    assert counters["router.classified"] == 1
    assert counters["validator.checked"] == 1


def test_store_fallback_is_in_memory(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    store = make_store()
    assert isinstance(store, InMemoryStore)
    store.save("x", {"status": "answered"})
    assert store.load("x")["status"] == "answered"


def test_api_health_and_chat():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    resp = client.post("/chat", json={
        "thread_id": "api-1",
        "question": "Is preventive care covered at no cost in-network?",
    })
    assert resp.status_code == 200
    assert resp.json()["status"] == "answered"


def test_api_human_review_round_trip():
    client = TestClient(app)
    resp = client.post("/chat", json={
        "thread_id": "api-2",
        "question": "My claim was denied, how do I appeal?",
    })
    assert resp.json()["status"] == "awaiting_human_review"
    resp = client.post("/chat/api-2/resume", json={"decision": "approved"})
    assert resp.json()["status"] == "answered"
