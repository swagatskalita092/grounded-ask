"""A real multi-step retrieval loop: retrieve -> judge -> reformulate ->
re-retrieve -> judge -> give up. This replaces the single-shot
retrieve-then-generate pipeline (cli.py) with one that can recover from a
failed first retrieval instead of refusing immediately.

Design choice, and why: the reformulation step is classical
pseudo-relevance-feedback (PRF) / Rocchio-style query expansion -- pull
distinctive terms out of the chunks a relaxed-threshold pass turns up, and
append them to the retrieval query -- not a hidden LLM call. This keeps the
loop deterministic and fully testable without an API key, for the same
reason DESIGN.md gives for the TF-IDF retriever itself. When a real model is
configured (llm.ClaudeAnswerEngine), the loop's control flow is unchanged;
only the final answer-generation step would use it.

Critical correctness property, and the bug this avoids: the expanded query
is used ONLY to re-run retrieval. The engine's answer() call and the
independent check_grounding() call always receive the real, original
question text -- never the expanded one. If the expanded query (which
contains words copied from a candidate chunk) were handed to the engine or
the grounding checker, "does this answer have real support" would become
tautological: of course a chunk's own borrowed words overlap that chunk.
test_agent_loop.py has a dedicated regression test for this
(test_reformulation_does_not_fabricate_support) because it is exactly the
kind of subtle self-cheating bug that looks like a working feature until
someone adversarially checks it, per this toolkit's own evidence standard.

Known, stated limit: reformulation here only has distinguishing terms to
expand with when the relaxed seed pass retrieves at least one chunk that
shares *some* token with the query, however weak. A question whose
vocabulary shares literally nothing with the corpus, even at min_score=0,
still correctly gives up -- this loop raises recall on buried/crowded-out
matches, it does not substitute for semantic (embedding-based) retrieval.
See README's "still open" list.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .grounding import GroundingReport, check_grounding
from .llm import AnswerEngine, AnswerResult
from .retriever import Retriever, ScoredChunk
from .support import GENERIC_TERMS as _STOPWORDS

_WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass
class AgentStep:
    """One recorded step of the loop, for the trace. The trace is a first-class
    output, not an afterthought: an agentic loop whose reasoning can't be
    inspected after the fact is not meaningfully different from a black box."""

    retrieval_query: str
    retrieved_ids: list[str]
    action: str  # "refused", "reformulated", "answered", "gave_up"
    detail: str = ""


@dataclass
class AgentResult:
    question: str
    result: AnswerResult
    report: GroundingReport
    steps: list[AgentStep] = field(default_factory=list)
    reformulated: bool = False


def _expand_query(
    retrieval_query: str, seed_chunks: list[ScoredChunk], top_n_terms: int = 5
) -> str:
    """Pseudo-relevance feedback: pull distinctive terms out of the weak-pass
    seed chunks and append them to the retrieval query.

    A first version of this picked the MOST common non-stopword terms across
    the seed chunks. That was wrong, and a real adversarial test case caught
    it (see test_agent_loop.py): when several seed chunks share boilerplate
    language (several near-miss policy documents all saying "please note the
    company policy document..."), the most frequent terms across the seed
    set are exactly that shared boilerplate -- which is usually already in
    the query -- not the one chunk's distinguishing vocabulary. Picking by
    LOWEST document-frequency within the seed set instead favors words that
    appear in only one or two seed chunks, i.e. the terms that actually
    distinguish a specific candidate from the others. Classical IDF
    reasoning, just applied to the seed pool rather than the whole corpus.
    """
    orig_terms = set(_WORD_RE.findall(retrieval_query.lower()))
    seed_df: Counter[str] = Counter()
    term_total: Counter[str] = Counter()
    for sc in seed_chunks:
        terms_in_chunk = {
            t
            for t in _WORD_RE.findall(sc.chunk.text.lower())
            if t not in _STOPWORDS and t not in orig_terms and len(t) > 3
        }
        for t in terms_in_chunk:
            seed_df[t] += 1
        for t in _WORD_RE.findall(sc.chunk.text.lower()):
            term_total[t] += 1
    if not seed_df:
        return retrieval_query
    # Rarest within the seed pool first; break ties by overall frequency
    # (favors a term that recurs within its one source chunk, a weak signal
    # of being a real topic word rather than a one-off).
    ranked = sorted(seed_df.items(), key=lambda kv: (kv[1], -term_total[kv[0]]))
    expansion_terms = [t for t, _ in ranked[:top_n_terms]]
    if not expansion_terms:
        return retrieval_query
    return retrieval_query + " " + " ".join(expansion_terms)


class RetrievalAgent:
    """retrieve -> judge -> reformulate -> re-retrieve -> judge -> give up.

    Bounded to max_reformulations attempts, so it provably terminates --
    an agentic loop with no termination guarantee is not something this
    toolkit's own evidence standard would let ship.
    """

    def __init__(
        self,
        retriever: Retriever,
        engine: AnswerEngine,
        max_reformulations: int = 2,
        k: int = 4,
    ):
        self.retriever = retriever
        self.engine = engine
        self.max_reformulations = max_reformulations
        self.k = k

    def ask(self, question: str) -> AgentResult:
        steps: list[AgentStep] = []
        retrieval_query = question
        reformulated = False

        retrieved = self.retriever.top_k(retrieval_query, k=self.k)
        # IMPORTANT: engine + grounding always see the real `question`,
        # never `retrieval_query` once it has been expanded -- see module
        # docstring for why.
        #
        # require_top_rank_support=True on this first pass: it behaves
        # identically to the plain single-shot pipeline (same retrieval,
        # same question, same rank-aware gate -- llm.py's
        # SafeAnswerEngine.answer docstring explains why that gate exists
        # and why it's specifically turned OFF again below, after
        # reformulation).
        result = self.engine.answer(question, retrieved, require_top_rank_support=True)
        report = check_grounding(question, result, retrieved, require_top_rank_support=True)

        attempt = 0
        while result.refused and attempt < self.max_reformulations:
            steps.append(
                AgentStep(
                    retrieval_query=retrieval_query,
                    retrieved_ids=[sc.chunk.chunk_id for sc in retrieved],
                    action="refused",
                    detail="no grounded answer on this pass; attempting reformulation",
                )
            )
            # A relaxed-threshold pass purely to harvest expansion
            # vocabulary -- never used to answer directly.
            seed = self.retriever.top_k(
                retrieval_query, k=max(self.k + 2, 6), min_score=0.0
            )
            new_query = _expand_query(retrieval_query, seed)
            if new_query == retrieval_query:
                break  # nothing left to expand with; another pass would be a no-op
            retrieval_query = new_query
            reformulated = True
            attempt += 1
            retrieved = self.retriever.top_k(retrieval_query, k=self.k)
            # require_top_rank_support=False here: this retrieval has been
            # deliberately widened via pseudo-relevance-feedback expansion
            # specifically because the unreformulated pass found nothing --
            # demanding the expanded pass's rank #1 chunk have overlap would
            # defeat the whole point of reformulating (see
            # llm.py's SafeAnswerEngine.answer and
            # test_agent_loop.py::test_reformulation_recovers_the_buried_answer,
            # whose target chunk is recovered at rank #2, not #1). Fabrication
            # protection on this wider pass is unchanged: every chunk must
            # still independently pass the same multi-term-capable lexical
            # check (test_reformulation_does_not_fabricate_support).
            result = self.engine.answer(question, retrieved, require_top_rank_support=False)
            report = check_grounding(question, result, retrieved, require_top_rank_support=False)
            steps.append(
                AgentStep(
                    retrieval_query=retrieval_query,
                    retrieved_ids=[sc.chunk.chunk_id for sc in retrieved],
                    action="reformulated",
                    detail="retried retrieval with a pseudo-relevance-feedback-expanded query",
                )
            )

        final_action = "answered" if not result.refused else "gave_up"
        steps.append(
            AgentStep(
                retrieval_query=retrieval_query,
                retrieved_ids=[sc.chunk.chunk_id for sc in retrieved],
                action=final_action,
            )
        )
        return AgentResult(
            question=question,
            result=result,
            report=report,
            steps=steps,
            reformulated=reformulated,
        )
