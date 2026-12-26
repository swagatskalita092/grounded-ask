"""Adversarial proof for the pgvector backend (vectorstore.py, RISKS.md 11 and 12).

Needs a PostgreSQL with pgvector 0.8 or newer:

    docker compose up -d
    export GROUNDEDASK_DATABASE_URL=postgresql://groundedask:groundedask@localhost:5434/groundedask
    pytest tests/test_vectorstore.py -v

Without GROUNDEDASK_DATABASE_URL these tests are skipped. CI always runs them.
Most use hand-made vectors, so they test the store and not the model.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np
import pytest

from groundedask.chunker import Chunk, load_corpus
from groundedask.vectorstore import DIMENSIONS, PgVectorStore

pytestmark = pytest.mark.skipif(
    not os.environ.get("GROUNDEDASK_DATABASE_URL"), reason="needs GROUNDEDASK_DATABASE_URL")

FIXTURES = Path(__file__).parent.parent / "fixtures" / "docs"


class FakeEmbedder:
    """Gives every text its own fixed vector and counts what it embeds."""

    def __init__(self):
        self.vectors: dict[str, np.ndarray] = {}
        self.embedded: list[str] = []

    def __call__(self, texts):
        self.embedded += texts
        for t in texts:
            if t not in self.vectors:
                rng = np.random.default_rng(len(self.vectors))
                self.vectors[t] = rng.normal(size=DIMENSIONS)
        return np.array([self.vectors[t] for t in texts])


def chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, source_path=cid, text=text)


@pytest.fixture
def make_store():
    stores = []

    def make(embedder=None, collection=None):
        kwargs = {"embedder": embedder} if embedder else {}
        store = PgVectorStore(collection or f"test-{uuid.uuid4()}", **kwargs)
        stores.append(store)
        return store

    yield make
    for store in stores:
        store.sync([])
        store.close()


class AppendOnlyStore(PgVectorStore):
    """Broken twin of sync(): adds and updates, but never removes."""

    def sync(self, chunks):
        old = [r.chunk for r in self.search(np.ones(DIMENSIONS), k=1000, min_score=-1)]
        new_ids = {c.chunk_id for c in chunks}
        return super().sync([*chunks, *(c for c in old if c.chunk_id not in new_ids)])


def test_a_deleted_paragraph_can_never_be_found_again(make_store):
    embed = FakeEmbedder()
    store = make_store(embed)
    secret = chunk("policy.md#1", "Old rule: 40 vacation days.")
    keep = chunk("policy.md#0", "Remote work needs approval.")
    store.sync([keep, secret])
    assert store.top_k(secret.text, k=1)[0].chunk == secret

    report = store.sync([keep])
    assert report.deleted == 1
    assert [r.chunk for r in store.top_k(secret.text, k=10, min_score=-1)] == [keep]


def test_an_append_only_store_does_return_the_deleted_paragraph(make_store):
    """Proves the test above bites."""
    embed = FakeEmbedder()
    good = make_store(embed)
    broken = AppendOnlyStore(good.collection, embedder=embed)
    secret, keep = chunk("a#1", "Old rule: 40 vacation days."), chunk("a#0", "Remote work needs approval.")
    broken.sync([keep, secret])
    broken.sync([keep])
    assert broken.top_k(secret.text, k=1)[0].chunk == secret
    broken.close()


def test_changed_text_replaces_the_old_text_and_its_vector(make_store):
    embed = FakeEmbedder()
    store = make_store(embed)
    store.sync([chunk("p#0", "The limit is 20 days.")])
    store.sync([chunk("p#0", "The limit is 25 days.")])
    found = store.top_k("The limit is 25 days.", k=5, min_score=-1)
    assert [r.chunk.text for r in found] == ["The limit is 25 days."]
    assert found[0].score == pytest.approx(1.0, abs=1e-5)


def test_only_new_or_changed_chunks_are_embedded(make_store):
    embed = FakeEmbedder()
    store = make_store(embed)
    chunks = [chunk(f"d#{i}", f"text {i}") for i in range(5)]
    store.sync(chunks)
    embed.embedded.clear()
    report = store.sync([*chunks[:4], chunk("d#4", "text 4, edited")])
    assert embed.embedded == ["text 4, edited"]
    assert (report.embedded, report.unchanged, report.deleted) == (1, 4, 0)


def test_a_failed_sync_leaves_the_old_collection_untouched(make_store):
    embed = FakeEmbedder()
    store = make_store(embed)
    old = chunk("d#0", "old")
    store.sync([old])

    def broken_model(texts):
        raise RuntimeError("model crashed")

    store._embed = broken_model
    with pytest.raises(RuntimeError):
        store.sync([chunk("d#1", "new")])  # would delete d#0 and add d#1
    store._embed = embed
    assert [r.chunk for r in store.top_k("old", k=5, min_score=-1)] == [old]


def test_collections_do_not_see_each_other(make_store):
    embed = FakeEmbedder()
    a, b = make_store(embed), make_store(embed)
    a.sync([chunk("x#0", "only in a")])
    b.sync([chunk("x#0", "only in b")])
    assert [r.chunk.text for r in a.top_k("only in b", k=5, min_score=-1)] == ["only in a"]


def test_a_small_collection_next_to_a_large_one_still_gets_k_results(make_store):
    """The index is searched before the collection filter is applied. The 2,000
    chunks of the large collection sit right next to the query, so without the
    iterative scan the small collection loses all of its results, silently."""
    rng = np.random.default_rng(0)
    embed = FakeEmbedder()

    def cluster(prefix, n, axis):
        points = rng.normal(0, 0.02, (n, DIMENSIONS))
        points[:, axis] += 1
        for i, p in enumerate(points):
            embed.vectors[f"{prefix}{i}"] = p
        return [chunk(f"{prefix}{i}", f"{prefix}{i}") for i in range(n)]

    large, small = make_store(embed), make_store(embed)
    large.sync(cluster("large", 2000, axis=0))
    small.sync(cluster("small", 5, axis=1))
    query = np.zeros(DIMENSIONS)
    query[0] = 1

    # The planner may choose an exact scan for a collection this small. These
    # settings make it use the vector index, as it does when both are large.
    for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        small._conn.execute(f"SET {setting} = off")
    assert small.search(query, k=4, min_score=-1, iterative=False) == []  # the silent failure
    assert len(small.search(query, k=4, min_score=-1)) == 4


def test_a_quote_in_the_text_is_stored_as_text(make_store):
    embed = FakeEmbedder()
    store = make_store(embed, collection=f"o'brien-{uuid.uuid4()}")
    nasty = chunk("n#0", "'); DROP TABLE groundedask_chunks; --")
    store.sync([nasty])
    assert store.top_k(nasty.text, k=1)[0].chunk == nasty


def test_same_ranking_and_scores_as_the_in_memory_retriever(make_store):
    from groundedask.embeddings import EmbeddingRetriever

    chunks = load_corpus(FIXTURES)
    memory, store = EmbeddingRetriever(chunks), make_store()
    store.sync(chunks)
    for question in ("How many vacation days do full-time employees get?",
                     "Can I telecommute full time without needing anyone's sign-off?"):
        a, b = memory.top_k(question), store.top_k(question)
        assert [r.chunk for r in a] == [r.chunk for r in b]
        assert [r.score for r in a] == pytest.approx([r.score for r in b], abs=1e-5)


@pytest.mark.parametrize("question", [
    "What is the company's policy on pet insurance reimbursement?",
    "Who is the current CEO of the company?",
])
def test_unsupported_questions_are_still_refused(make_store, question):
    from groundedask.llm import SafeAnswerEngine

    chunks = load_corpus(FIXTURES)
    store = make_store()
    store.sync(chunks)
    retrieved = store.top_k(question)
    assert retrieved  # something is always similar; that must not be enough
    assert SafeAnswerEngine().answer(question, retrieved).refused


def test_a_long_sync_does_not_block_other_programs(make_store):
    """While one collection is being embedded, another store can open, write and search."""
    embed = FakeEmbedder()
    slow, seen = make_store(embed), []

    def embed_slowly(texts):
        other = make_store(FakeEmbedder())
        other._conn.execute("SET lock_timeout = '2s'")
        other.sync([chunk("o#0", "other text")])
        seen.append(len(other.top_k("other text", k=1, min_score=-1)))
        return embed(texts)

    slow._embed = embed_slowly
    slow.sync([chunk("s#0", "slow text")])
    assert seen == [1]


def test_a_database_restart_does_not_break_the_search(make_store):
    import psycopg

    store = make_store(FakeEmbedder())
    store.sync([chunk("a#0", "Parking is free.")])
    pid = store._conn.info.backend_pid
    with psycopg.connect(os.environ["GROUNDEDASK_DATABASE_URL"], autocommit=True) as other:
        other.execute("SELECT pg_terminate_backend(%s)", (pid,))
    assert [r.chunk.chunk_id for r in store.top_k("Parking is free.")] == ["a#0"]
    assert store._conn.info.backend_pid != pid


def test_the_page_shows_the_text_that_was_checked(make_store):
    """Another program may index new text while the page runs. The page must not show the old text next to it."""
    from fastapi.testclient import TestClient

    from groundedask.answering import Claim, Draft
    from groundedask.web import create_app

    class Quoting:
        def draft(self, question, chunks):
            return Draft([Claim(chunks[0].chunk.text, chunks[0].chunk.chunk_id, chunks[0].chunk.text)])

    store = make_store(FakeEmbedder())
    store.sync([chunk("a#0", "The stapler is on floor two.")])
    client = TestClient(create_app(store, Quoting(), {"a#0": "The stapler is on floor two."}), base_url="http://localhost")
    store.sync([chunk("a#0", "The stapler is on floor nine.")])
    answer = client.post("/ask", json={"question": "Where is the stapler?"}).json()
    assert answer["claims"][0]["quote"] == answer["passages"]["a#0"] == "The stapler is on floor nine."


def test_the_end_of_a_long_document_can_be_found(make_store, tmp_path):
    """The model ignores everything after 512 tokens, so one chunk per long paragraph loses text."""
    filler = " ".join(f"Sentence number {i} talks about ordinary matters of the office." for i in range(200))
    (tmp_path / "big.md").write_text(filler + " Whales sing in the Atlantic ocean.")
    for i in range(6):
        (tmp_path / f"o{i}.md").write_text(f"Rules about parking, garage and bicycles, part {i}.")
    store = make_store()
    store.sync(load_corpus(tmp_path))
    assert "Whales" in store.top_k("Which animals sing in the ocean?", k=1)[0].chunk.text
