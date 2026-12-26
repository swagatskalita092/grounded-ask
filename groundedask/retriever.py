"""Deterministic keyword/TF-IDF-style retrieval over chunks. No embedding API.

Why this and not a real embedding model: see DESIGN.md. The risk this
project is actually testing lives in the generation/grounding layer, not
retrieval quality, and this keeps the whole harness reproducible with no
API key and no network call.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import Chunk

_WORD_RE = re.compile(r"[a-z0-9']+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk], min_score: float = 0.05):
        """`min_score` guards the engine without a model, where one shared word can
        already look like support. The score falls with the length of a passage, so
        the limit also hides good matches. Use 0 when every claim is checked later."""
        self.chunks = chunks
        self.min_score = min_score
        self._doc_tokens = [_tokenize(c.text) for c in chunks]
        self._df = Counter()
        for tokens in self._doc_tokens:
            for term in set(tokens):
                self._df[term] += 1
        self._n_docs = max(len(chunks), 1)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        # Smoothed IDF; terms absent from the corpus get a high default
        # weight so a question using an out-of-corpus word doesn't silently
        # match everything equally (helps invariant 3's "not found" case).
        return math.log((self._n_docs + 1) / (df + 1)) + 1.0

    def top_k(self, query: str, k: int = 4, min_score: float | None = None) -> list[ScoredChunk]:
        min_score = self.min_score if min_score is None else min_score
        q_terms = _tokenize(query)
        if not q_terms:
            return []
        scored: list[ScoredChunk] = []
        for chunk, tokens in zip(self.chunks, self._doc_tokens):
            if not tokens:
                continue
            tf = Counter(tokens)
            doc_len = len(tokens)
            score = 0.0
            for term in q_terms:
                if term in tf:
                    score += (tf[term] / doc_len) * self._idf(term)
            if score > 0:
                scored.append(ScoredChunk(chunk=chunk, score=score))
        scored.sort(key=lambda sc: sc.score, reverse=True)
        return [sc for sc in scored[:k] if sc.score >= min_score]
