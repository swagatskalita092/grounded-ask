from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from groundedask.answering import Claim, Draft
from groundedask.chunker import load_corpus
from groundedask.retriever import Retriever
from groundedask.web import build, create_app

DOCS = Path(__file__).parent.parent / "fixtures" / "docs"


@pytest.fixture
def client(monkeypatch):
    for name in ("GROUNDEDASK_DATABASE_URL", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return TestClient(build(DOCS))


def test_page_and_answers_work_without_a_key_or_database(client):
    assert "GroundedAsk" in client.get("/").text
    assert client.get("/info").json()["mode"].startswith("keyword search, passages only")
    a = client.post("/ask", json={"question": "How many vacation days do employees accrue?"}).json()
    assert not a["refused"] and a["claims"][0]["quote"] in a["passages"][a["claims"][0]["chunk_id"]]
    assert client.post("/ask", json={"question": "What is the dress code?"}).json()["refused"]


@pytest.mark.parametrize("question", ["", "a", "x" * 501])
def test_empty_and_very_long_questions_are_rejected(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_an_error_does_not_reveal_its_message():
    class Broken:
        def draft(self, question, chunks):
            raise RuntimeError("key=abc123")

    chunks = load_corpus(DOCS)
    client = TestClient(create_app(Retriever(chunks), Broken(), {}))
    r = client.post("/ask", json={"question": "How many vacation days?"})
    assert r.status_code == 502 and "abc123" not in r.text


def test_the_page_never_inserts_html():
    page = (Path(__file__).parent.parent / "groundedask" / "page.html").read_text()
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page


def test_removed_claims_are_reported():
    class Lying:
        def draft(self, question, chunks):
            return Draft([Claim("You get 99 days.", chunks[0].chunk.chunk_id, "You get 99 days off every year")])

    chunks = load_corpus(DOCS)
    a = TestClient(create_app(Retriever(chunks), Lying(), {})).post("/ask", json={"question": "vacation days?"}).json()
    assert a["refused"] and len(a["dropped"]) == 1
