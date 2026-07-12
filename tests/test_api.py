"""Smoke tests for the TracHeal API.

Run with no API keys configured: every /api/generate call exercises the
deterministic mock path, so nothing here touches the network.
"""

import json

import pytest

from api.index import app, clean_json, tfidf_score, MAX_NOTE_CHARS, MOCK_RESPONSE


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ── Retrieval ────────────────────────────────────────────────────────────────

def test_tfidf_ranks_relevant_chunk_first():
    chunks = [
        {"chunk": "cardiology referral for heart failure follow-up", "source": "a"},
        {"chunk": "pharmacy dispensed aspirin and furosemide tablets", "source": "b"},
        {"chunk": "the weather in dubai is sunny most days", "source": "c"},
    ]
    ranked = tfidf_score("patient needs cardiology follow-up for heart failure", chunks)
    assert ranked[0]["source"] == "a"
    assert ranked[0]["score"] > ranked[-1]["score"]


def test_tfidf_empty_chunks_returns_empty():
    assert tfidf_score("any query", []) == []


def test_tfidf_no_overlap_scores_zero():
    chunks = [{"chunk": "completely unrelated words here", "source": "x"}]
    ranked = tfidf_score("zzz qqq vvv", chunks)
    assert ranked[0]["score"] == 0.0


# ── JSON cleaning ────────────────────────────────────────────────────────────

def test_clean_json_strips_markdown_fences():
    raw = '```json\n{"a": 1}\n```'
    assert json.loads(clean_json(raw)) == {"a": 1}


def test_clean_json_extracts_embedded_object():
    raw = 'Sure! Here is the JSON you asked for: {"risk_level": "high"} hope that helps'
    assert json.loads(clean_json(raw)) == {"risk_level": "high"}


# ── Endpoints (mock mode, no keys) ──────────────────────────────────────────

def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


def test_generate_mock_mode_returns_full_schema(client):
    note = "67-year-old male with type 2 diabetes, foot wound infection, discharged on 5 medications."
    r = client.post("/api/generate", json={"note": note})
    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] is True
    assert body["source"] == "mock"  # no keys configured in tests
    for key in ("summary", "risk_score", "risk_level", "risk_factors", "barriers",
                "interventions", "symptom_checks", "escalation_triggers",
                "risk_drivers", "rag_sources", "audit"):
        assert key in body, f"missing {key}"
    assert body["audit"]["retrieval_method"] == "TF-IDF Cosine Similarity"
    assert 1 <= len(body["rag_sources"]) <= 3
    assert body["risk_score"] == MOCK_RESPONSE["risk_score"]


def test_generate_rejects_short_note(client):
    r = client.post("/api/generate", json={"note": "too short"})
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_generate_rejects_oversized_note(client):
    r = client.post("/api/generate", json={"note": "x" * (MAX_NOTE_CHARS + 1)})
    assert r.status_code == 413
    assert "error" in r.get_json()


def test_generate_rejects_non_pdf_upload(client):
    import io
    r = client.post(
        "/api/generate",
        data={"file": (io.BytesIO(b"not a pdf"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400
