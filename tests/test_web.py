from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from groundedask import web
from groundedask.answering import Claim, Draft
from groundedask.chunker import load_corpus
from groundedask.retriever import Retriever
from groundedask.web import build, create_app

DOCS = Path(__file__).parent.parent / "fixtures" / "docs"


@pytest.fixture
def client(monkeypatch):
    for name in ("GROUNDEDASK_DATABASE_URL", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return TestClient(build(DOCS), base_url="http://localhost")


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
    client = TestClient(create_app(Retriever(chunks), Broken(), {}), base_url="http://localhost")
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
    a = TestClient(create_app(Retriever(chunks), Lying(), {}), base_url="http://localhost").post("/ask", json={"question": "vacation days?"}).json()
    assert a["refused"] and len(a["dropped"]) == 1


def app(engine, **kw):
    chunks = load_corpus(DOCS)
    return TestClient(create_app(Retriever(chunks), engine, {}, **kw), base_url="http://localhost")


class Silent:
    calls = 0

    def draft(self, question, chunks):
        Silent.calls += 1
        return Draft([])


def test_a_foreign_host_name_is_refused():
    assert app(Silent()).get("/info", headers={"host": "evil.example"}).status_code == 400
    assert app(Silent(), hosts=["demo.example"]).get("/info", headers={"host": "demo.example"}).status_code == 200


def test_spaces_are_not_a_question(client):
    assert client.post("/ask", json={"question": "      "}).status_code == 422


def test_the_daily_limit_stops_model_calls():
    client, Silent.calls = app(Silent(), daily_limit=2), 0
    codes = [client.post("/ask", json={"question": "vacation days?"}).status_code for _ in range(4)]
    assert codes == [200, 200, 429, 429] and Silent.calls == 2


def test_one_slow_answer_does_not_block_the_others():
    """All three must be inside the model call at the same time, or the barrier breaks."""
    barrier = threading.Barrier(3, timeout=10)

    class Meeting:
        def draft(self, question, chunks):
            barrier.wait()
            return Draft([])

    client = app(Meeting())
    with ThreadPoolExecutor(3) as pool:
        codes = list(pool.map(lambda _: client.post("/ask", json={"question": "vacation days?"}).status_code, range(3)))
    assert codes == [200] * 3


def test_unreadable_files_are_named_on_the_page(tmp_path, monkeypatch):
    for name in ("GROUNDEDASK_DATABASE_URL", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "a.md").write_text("The office opens at nine.")
    (tmp_path / "contract.pdf").write_text("x")
    assert TestClient(build(tmp_path), base_url="http://localhost").get("/info").json()["skipped"] == ["contract.pdf"]
    assert "i.skipped" in (Path(__file__).parent.parent / "groundedask" / "page.html").read_text(encoding="utf-8")


def test_with_a_model_keyword_search_finds_a_word_in_a_long_passage(tmp_path, monkeypatch):
    monkeypatch.delenv("GROUNDEDASK_DATABASE_URL", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    (tmp_path / "a.md").write_text("The stapler lives in our blue cabinet. " + " ".join(f"word{i}" for i in range(60)))
    monkeypatch.setattr(web, "GeminiEngine", type("Fake", (Silent,), {"model": "fake"}))
    client = TestClient(build(tmp_path), base_url="http://localhost")
    assert client.post("/ask", json={"question": "stapler location"}).json()["retrieved"] == ["a.md#0"]
