"""Real semantic retrieval: dense embeddings + cosine similarity, replacing
TF-IDF's keyword/IDF scoring. Same `top_k()` interface as retriever.Retriever
(drop-in replacement), so cli.py and eval/run_eval.py can pick either at
runtime via --retrieval.

Model: BAAI/bge-small-en-v1.5 via fastembed (ONNX runtime, no torch needed --
~130MB on first run, cached locally after that; ~0.1s per query on CPU).
Chosen over sentence-transformers specifically to keep the dependency and
install-time footprint small for a portfolio CLI, not because it's the only
option -- see DESIGN.md's decision table.

IMPORTANT, read before wiring this into anything else: this module changes
RETRIEVAL ONLY. It deliberately does NOT change what counts as "support" in
llm.py/support.py, which remains strictly lexical. See DESIGN.md's "Decision
NOT made" entry and ENGINEERING_JOURNAL.md for why extending the grounding
check itself to accept embedding similarity was tried, measured, and
rejected: a real adversarial case in this corpus (a topically-related but
factually wrong question) scores a HIGHER cosine similarity against its
nearest document than genuine paraphrases score against their correct one.
A similarity threshold permissive enough to accept real paraphrases would
accept that wrong case too. Retrieval and grounding are different problems
with different safety requirements, and this project's answer-or-refuse
guarantee depends on grounding staying lexical.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .chunker import Chunk
from .retriever import ScoredChunk

_MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def _load_model():
    # Imported lazily so tfidf-only usage (the default) never pays for
    # fastembed/onnxruntime import time or needs the dependency installed.
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=_MODEL_NAME)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


@dataclass
class EmbeddingRetriever:
    """Embeds the whole corpus once at construction time, then scores a
    query by cosine similarity. `score` here is a cosine similarity in
    [-1, 1] (in practice [0, 1] for this model on natural text) -- NOT on
    the same scale as Retriever's TF-IDF score, so min_score defaults
    differ between the two classes. Do not compare the two scores directly.
    """

    chunks: list[Chunk]

    def __post_init__(self) -> None:
        model = _load_model()
        texts = [c.text for c in self.chunks]
        embs = np.array(list(model.embed(texts))) if texts else np.zeros((0, 384))
        self._doc_embs = _normalize(embs)
        self._model = model

    def top_k(self, query: str, k: int = 4, min_score: float = 0.0) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        qemb = np.array(list(self._model.embed([query])))[0]
        qemb = qemb / (np.linalg.norm(qemb) or 1.0)
        sims = self._doc_embs @ qemb
        order = np.argsort(-sims)
        results = []
        for i in order[:k]:
            score = float(sims[i])
            if score >= min_score:
                results.append(ScoredChunk(chunk=self.chunks[i], score=score))
        return results
