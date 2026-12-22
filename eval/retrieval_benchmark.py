#!/usr/bin/env python3
"""Which search finds the right document, on a corpus big enough to tell?

run_eval.py uses 3 small documents, where almost any search finds the right
one. This uses SciFact (BEIR version): 5,183 research abstracts and 300 test
claims with human relevance labels. It measures search only, not answers.

    pip install pyarrow
    python eval/retrieval_benchmark.py

Needs GROUNDEDASK_DATABASE_URL (see docker-compose.yml). Downloads the data
from Hugging Face on first use; it is not stored in this repo.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from groundedask.chunker import Chunk
from groundedask.embeddings import _normalize
from groundedask.retriever import Retriever
from groundedask.vectorstore import PgVectorStore, embed_with_model

from hybrid import CANDIDATES, add_word_index, drop_word_index, fuse, keyword_search, rerank

K = 10
OUT = Path(__file__).parent / "retrieval_benchmark.json"


def load_scifact():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def rows(name):
        path = hf_hub_download("BeIR/scifact", f"{name}/{name}-00000-of-00001.parquet", repo_type="dataset")
        return pq.read_table(path).to_pylist()

    chunks = [Chunk(r["_id"], "scifact", f"{r['title']}\n{r['text']}") for r in rows("corpus")]
    queries = {r["_id"]: r["text"] for r in rows("queries")}
    relevant: dict[str, set[str]] = {}
    with open(hf_hub_download("BeIR/scifact-qrels", "test.tsv", repo_type="dataset")) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(r["score"]) > 0:
                relevant.setdefault(r["query-id"], set()).add(r["corpus-id"])
    return chunks, {q: queries[q] for q in relevant}, relevant


def score(ranked: dict[str, list[str]], relevant, times) -> dict:
    def recall(k):
        return statistics.mean(len(set(ranked[q][:k]) & rel) / len(rel) for q, rel in relevant.items())

    mrr = statistics.mean(
        next((1 / i for i, d in enumerate(ranked[q], 1) if d in rel), 0.0) for q, rel in relevant.items())
    return {"recall@5": round(recall(5), 3), "recall@10": round(recall(10), 3), "mrr@10": round(mrr, 3),
            "median_search_ms": round(statistics.median(times) * 1000, 2)}


def timed(search, queries):
    ranked, times = {}, []
    for q, arg in queries.items():
        t0 = time.perf_counter()
        ranked[q] = search(arg)
        times.append(time.perf_counter() - t0)
    return ranked, times


def main() -> None:
    chunks, queries, relevant = load_scifact()
    print(f"{len(chunks)} documents, {len(queries)} questions")
    results = {}

    tfidf = Retriever(chunks)
    ranked, times = timed(lambda q: [r.chunk.chunk_id for r in tfidf.top_k(q, K, min_score=0)], queries)
    results["tfidf"] = score(ranked, relevant, times)

    store = PgVectorStore("scifact-benchmark")
    store.sync([])
    vectors: dict[str, np.ndarray] = {}

    def recording_embedder(texts):
        out = embed_with_model(texts)
        vectors.update(zip(texts, out, strict=True))
        return out

    store._embed = recording_embedder
    t0 = time.perf_counter()
    store.sync(chunks)
    first_sync = time.perf_counter() - t0
    t0 = time.perf_counter()
    again = store.sync(chunks)
    second_sync = time.perf_counter() - t0
    assert again.embedded == 0
    store._conn.execute("ANALYZE groundedask_chunks")

    docs = _normalize(np.array([vectors[c.text] for c in chunks]))
    qvecs = dict(zip(queries, _normalize(embed_with_model(list(queries.values()))), strict=True))

    exact, times = timed(lambda v: [chunks[i].chunk_id for i in np.argsort(-(docs @ v))[:K]], qvecs)
    results["embedding (exact, in memory)"] = score(exact, relevant, times)
    approx, times = timed(lambda v: [r.chunk.chunk_id for r in store.search(v, K, min_score=-1)], qvecs)
    results["embedding (pgvector, HNSW)"] = score(approx, relevant, times)

    add_word_index(store)
    ids = lambda found: [r.chunk.chunk_id for r in found[:K]]  # noqa: E731
    words, times = timed(lambda q: ids(keyword_search(store, q, K)), queries)
    results["PostgreSQL full-text search"] = score(words, relevant, times)

    both = {q: (text, qvecs[q]) for q, text in queries.items()}

    def candidates(text, v):
        return fuse(store.search(v, CANDIDATES, min_score=-1), keyword_search(store, text, CANDIDATES))

    hybrid, times = timed(lambda a: ids(candidates(*a)), both)
    results["hybrid"] = score(hybrid, relevant, times)
    rerank("warm up", keyword_search(store, "cells", 1))
    reranked, times = timed(lambda a: ids(rerank(a[0], store.search(a[1], CANDIDATES, min_score=-1))), both)
    results["vector + reranker"] = score(reranked, relevant, times)
    reranked, times = timed(lambda a: ids(rerank(a[0], candidates(*a)[:CANDIDATES])), both)
    results["hybrid + reranker"] = score(reranked, relevant, times)

    plan = "\n".join(r[0][:120] for r in store._conn.execute(
        "EXPLAIN SELECT 1 FROM groundedask_chunks WHERE collection = 'scifact-benchmark' "
        "ORDER BY embedding <=> (SELECT embedding FROM groundedask_chunks LIMIT 1) LIMIT 10").fetchall())
    report = {
        "dataset": "BeIR/scifact test", "documents": len(chunks), "questions": len(queries), "results": results,
        "index_agreement_with_exact_top10": round(
            statistics.mean(len(set(exact[q]) & set(approx[q])) / K for q in queries), 3),
        "first_sync_seconds": round(first_sync, 1), "unchanged_sync_seconds": round(second_sync, 2),
        "uses_vector_index": "groundedask_chunks_embedding" in plan,
        "note": "search time excludes embedding the question",
    }
    store.sync([])
    drop_word_index(store)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
