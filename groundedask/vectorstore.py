"""Persistent vector search in PostgreSQL with pgvector.

EmbeddingRetriever (embeddings.py) embeds the whole corpus again on every
run and compares the question with every chunk. This module stores the
embeddings instead, so a run only embeds what changed, and searches them
through an HNSW index. Same `top_k()` interface, same model, so it is a
drop-in retrieval backend. Like the other backends it only changes which
chunks are found: what counts as support stays in support.py.

Two things can go wrong here that cannot go wrong in memory, and both would
be silent (RISKS.md invariants 11 and 12):

- The database can hold text that is no longer in the documents. `sync()`
  makes a collection match the documents exactly, including deletions.
- An approximate index is searched first and filtered by collection after.
  A small collection next to a large one can then come back short or empty.
  `top_k()` turns on pgvector's iterative scan so the search continues until
  it has k results.
"""
from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .chunker import Chunk
from .embeddings import _MODEL_NAME, _load_model
from .retriever import ScoredChunk

Embedder = Callable[[Sequence[str]], np.ndarray]

DIMENSIONS = 384  # BAAI/bge-small-en-v1.5
MIN_PGVECTOR = (0, 8)  # iterative scan

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS groundedask_chunks (
    collection   text NOT NULL,
    chunk_id     text NOT NULL,
    source_path  text NOT NULL,
    content      text NOT NULL,
    content_hash text NOT NULL,
    embedding    vector({DIMENSIONS}) NOT NULL,
    PRIMARY KEY (collection, chunk_id)
);
CREATE INDEX IF NOT EXISTS groundedask_chunks_embedding
    ON groundedask_chunks USING hnsw (embedding vector_cosine_ops);
"""


def embed_with_model(texts: Sequence[str]) -> np.ndarray:
    return np.array(list(_load_model().embed(list(texts))))


def _hash(text: str) -> str:
    # The model name is part of the hash: vectors from two models are not
    # comparable, so changing the model must re-embed everything.
    return hashlib.sha256(f"{_MODEL_NAME}\n{text}".encode()).hexdigest()


def _literal(vector: np.ndarray) -> str:
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


@dataclass(frozen=True)
class SyncReport:
    embedded: int
    unchanged: int
    deleted: int


class PgVectorStore:
    """One collection of chunks. Use one collection per document folder."""

    def __init__(self, collection: str = "default", dsn: str | None = None,
                 embedder: Embedder = embed_with_model):
        import psycopg

        dsn = dsn or os.environ.get("GROUNDEDASK_DATABASE_URL")
        if not dsn:
            raise RuntimeError("Set GROUNDEDASK_DATABASE_URL to use the pgvector backend.")
        self.collection = collection
        self._embed = embedder
        self._dsn = dsn
        self._conn = psycopg.connect(dsn, autocommit=True)
        if not self._schema_ready():
            # Only when needed: these statements lock the table for everyone.
            with self._conn.transaction():
                self._conn.execute("SELECT pg_advisory_xact_lock(hashtext('groundedask_schema'))")
                self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                self._conn.execute(_SCHEMA)
        version = self._conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        if tuple(int(p) for p in version.split(".")[:2]) < MIN_PGVECTOR:
            raise RuntimeError(f"pgvector 0.8 or newer is needed, found {version}.")

    def _schema_ready(self) -> bool:
        return self._conn.execute(
            "SELECT to_regclass('groundedask_chunks_embedding') IS NOT NULL").fetchone()[0]

    def close(self) -> None:
        self._conn.close()

    def sync(self, chunks: Sequence[Chunk]) -> SyncReport:
        """Make the stored collection match `chunks` exactly.

        Only new or changed text is embedded. Embedding can take minutes, so it
        happens first, without a transaction. The writes then happen together
        in one short transaction: a search running at the same time sees either
        the old collection or the new one, never a mix. A lock per collection
        keeps two syncs of the same documents from overlapping.
        """
        wanted = {c.chunk_id: (c, _hash(c.text)) for c in chunks}
        if len(wanted) != len(chunks):
            raise ValueError("chunk ids must be unique within a collection")
        self._conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (self.collection,))
        try:
            stored = dict(self._conn.execute(
                "SELECT chunk_id, content_hash FROM groundedask_chunks WHERE collection = %s",
                (self.collection,)).fetchall())
            changed = [(c, h) for c, h in wanted.values() if stored.get(c.chunk_id) != h]
            gone = [cid for cid in stored if cid not in wanted]
            vectors = self._embed([c.text for c, _ in changed]) if changed else []
            with self._conn.transaction():
                if gone:
                    self._conn.execute(
                        "DELETE FROM groundedask_chunks WHERE collection = %s AND chunk_id = ANY(%s)",
                        (self.collection, gone))
                with self._conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO groundedask_chunks
                            (collection, chunk_id, source_path, content, content_hash, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (collection, chunk_id) DO UPDATE SET
                            source_path = EXCLUDED.source_path, content = EXCLUDED.content,
                            content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding
                        """,
                        [(self.collection, c.chunk_id, c.source_path, c.text, h, _literal(v))
                         for (c, h), v in zip(changed, vectors, strict=True)])
        finally:
            self._conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (self.collection,))
        return SyncReport(embedded=len(changed), unchanged=len(wanted) - len(changed), deleted=len(gone))

    def top_k(self, query: str, k: int = 4, min_score: float = 0.0) -> list[ScoredChunk]:
        return self.search(self._embed([query])[0], k, min_score)

    def search(self, vector: np.ndarray, k: int = 4, min_score: float = 0.0,
               iterative: bool = True) -> list[ScoredChunk]:
        """`iterative=False` exists only so the tests can show what goes wrong without it."""
        import psycopg

        try:
            return self._search(vector, k, min_score, iterative)
        except psycopg.OperationalError:
            if not self._conn.closed:
                raise
            # The database was restarted. Reading again is safe, so connect and try once more.
            self._conn = psycopg.connect(self._dsn, autocommit=True)
            return self._search(vector, k, min_score, iterative)

    def _search(self, vector: np.ndarray, k: int, min_score: float, iterative: bool) -> list[ScoredChunk]:
        literal = _literal(vector)
        with self._conn.transaction():
            self._conn.execute(
                "SELECT set_config('hnsw.iterative_scan', %s, true), set_config('hnsw.ef_search', %s, true)",
                ("strict_order" if iterative else "off", str(min(max(40, k), 1000))))
            rows = self._conn.execute(
                """
                SELECT chunk_id, source_path, content, 1 - (embedding <=> %s::vector)
                FROM groundedask_chunks
                WHERE collection = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (literal, self.collection, literal, k)).fetchall()
        return [ScoredChunk(chunk=Chunk(chunk_id=i, source_path=p, text=t), score=float(s))
                for i, p, t, s in rows if s >= min_score]
