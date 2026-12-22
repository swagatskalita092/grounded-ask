"""Hybrid search and reranking: tried, measured, and not used.

Vector search finds rewordings and keyword search finds exact names, so
merging them (reciprocal rank fusion) and letting a cross-encoder reorder the
result is the usual advice. On SciFact both made this project's search worse
(eval/README.md), so the tool itself uses plain vector search. The code stays
here so retrieval_benchmark.py can repeat the comparison.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from groundedask.chunker import Chunk
from groundedask.retriever import ScoredChunk
from groundedask.vectorstore import PgVectorStore

RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20
_RRF_K = 60  # the usual constant from the original paper, not tuned here


_WORDS = """
ALTER TABLE groundedask_chunks ADD COLUMN IF NOT EXISTS
    words tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;
CREATE INDEX IF NOT EXISTS groundedask_chunks_words ON groundedask_chunks USING gin (words);
"""


def add_word_index(store: PgVectorStore) -> None:
    store._conn.execute(_WORDS)


def drop_word_index(store: PgVectorStore) -> None:
    store._conn.execute("ALTER TABLE groundedask_chunks DROP COLUMN IF EXISTS words")


def keyword_search(store: PgVectorStore, query: str, k: int = 4) -> list[ScoredChunk]:
    """PostgreSQL full-text search: any word may match, more matches close together rank higher."""
    rows = store._conn.execute(
        """
        WITH q AS (SELECT replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery AS words)
        SELECT chunk_id, source_path, content, ts_rank_cd(c.words, q.words, 1) AS score
        FROM groundedask_chunks c, q
        WHERE collection = %s AND c.words @@ q.words
        ORDER BY score DESC, chunk_id
        LIMIT %s
        """, (query, store.collection, k)).fetchall()
    return [ScoredChunk(chunk=Chunk(chunk_id=i, source_path=p, text=t), score=float(s)) for i, p, t, s in rows]


def fuse(*rankings: Sequence[ScoredChunk]) -> list[ScoredChunk]:
    """Reciprocal rank fusion: each list adds 1 / (60 + rank) to a chunk's score."""
    scores: dict[str, float] = {}
    chunks = {}
    for ranking in rankings:
        for rank, r in enumerate(ranking, 1):
            chunks[r.chunk.chunk_id] = r.chunk
            scores[r.chunk.chunk_id] = scores.get(r.chunk.chunk_id, 0.0) + 1 / (_RRF_K + rank)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [ScoredChunk(chunk=chunks[cid], score=scores[cid]) for cid in order]


@lru_cache(maxsize=1)
def _load_reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=RERANK_MODEL)


def rerank(query: str, candidates: Sequence[ScoredChunk]) -> list[ScoredChunk]:
    if not candidates:
        return []
    scores = list(_load_reranker().rerank(query, [c.chunk.text for c in candidates]))
    order = np.argsort(-np.array(scores), kind="stable")
    return [ScoredChunk(chunk=candidates[i].chunk, score=float(scores[i])) for i in order]
