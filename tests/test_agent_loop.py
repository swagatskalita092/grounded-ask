"""Adversarial proof for the multi-step retrieval loop (agent.py), same
discipline as test_adversarial.py: don't just show it works on a happy case,
show it actually discriminates -- it must recover an answer a single-shot
pass misses, AND it must not let that recovery fabricate support for a
question that genuinely isn't answered anywhere in the corpus.

The corpus below is a synthetic fixture, not the real fixtures/docs/ corpus,
built specifically to isolate this mechanism -- same reasoning llm.py's
BrokenAnswerEngine gives for being a deliberately engineered stand-in rather
than natural text: a natural-language example that happens to trip the right
score thresholds would be an accident to find and a nightmare to maintain,
and would invite exactly the suspicion that it was quietly reverse-engineered
from the test. Here every number is checked and printed (see
scripts/_demo_agent_loop.py, kept for anyone who wants to regenerate or
re-derive these fixtures), not hand-tuned by guesswork.
"""
from __future__ import annotations

from groundedask.agent import RetrievalAgent, _expand_query
from groundedask.chunker import Chunk
from groundedask.llm import SafeAnswerEngine
from groundedask.retriever import Retriever

# One chunk genuinely answers the question, but is phrased very differently
# from it and buried in a long paragraph (diluting its term frequency). Six
# distractor chunks share only generic/boilerplate vocabulary with both the
# question and each other -- enough to crowd the real answer out of a
# single-shot top-4 retrieval, without actually supporting the question
# themselves.
_TARGET_TEXT = (
    "Please note that company policy on time off is reviewed by the "
    "document owner every year, and employees should look at the internal "
    "intranet for the most up to date wording before making any plans, "
    "since older printed copies may not reflect what the committee most "
    "recently decided for this and future years, and the committee meets "
    "twice a year to discuss updates, revisions, and open questions "
    "submitted by staff through the usual internal feedback channel "
    "before each cycle begins, with minutes published afterward for "
    "anyone who could not attend the session in person or by video call "
    "that day. After five continuous years of employment an employee "
    "becomes eligible to request a paid sabbatical of up to one month, "
    "subject to manager and department head approval, and should plan "
    "the request well ahead of the intended start date to leave time "
    "for scheduling."
)
_DISTRACTOR_TEXTS = [
    "Please note the company policy document about parking; employees should read it during their first week of work.",
    "The company policy document on expense reports explains what employees need to note before each work day.",
    "Please read the company policy document about office supplies; employees should note it applies to every work day.",
    "The company policy document on badge access applies to all employees; please note this during the work day.",
    "Employees should please note the company policy document about printer access applies throughout the work week.",
    "The company policy document about guest visitors explains what employees must note before each working day.",
]

_QUESTION = (
    "Please note the company policy document about employee time off: "
    "after how many years of work can an employee request extended "
    "personal leave, and does my manager also have to give the green "
    "light beforehand?"
)

_UNRELATED_QUESTION = "What color is the carpet in the main building lobby?"


def _build_retriever() -> Retriever:
    chunks = [Chunk("synthetic#0", "synthetic", _TARGET_TEXT)]
    for i, text in enumerate(_DISTRACTOR_TEXTS, start=1):
        chunks.append(Chunk(f"synthetic#{i}", "synthetic", text))
    return Retriever(chunks)


def test_single_shot_misses_the_buried_answer():
    """Confirms the premise: without reformulation, pass-1 retrieval really
    does crowd the target chunk out of top-k, so the baseline correctly
    refuses rather than guessing -- safe, but incomplete."""
    retriever = _build_retriever()
    agent = RetrievalAgent(retriever, SafeAnswerEngine(), max_reformulations=0)
    result = agent.ask(_QUESTION)
    assert result.result.refused is True
    assert result.result.cited_chunk_ids == []
    assert result.report.ok  # refusing is itself a correctly-grounded outcome


def test_reformulation_recovers_the_buried_answer():
    """The actual claim: given one more pass, the loop finds and cites the
    real answer instead of giving up."""
    retriever = _build_retriever()
    agent = RetrievalAgent(retriever, SafeAnswerEngine(), max_reformulations=2)
    result = agent.ask(_QUESTION)
    assert result.result.refused is False
    assert result.result.cited_chunk_ids == ["synthetic#0"]
    assert result.report.ok
    assert result.reformulated is True


def test_reformulation_does_not_fabricate_support():
    """The critical safety property: reformulation only changes which
    chunks get RETRIEVED. It must never change what counts as a grounded
    answer. A question with zero genuine lexical support anywhere in the
    corpus must still be refused, even after the loop has retrieved real
    (but irrelevant) chunks via expansion -- expanding the retrieval query
    must not let borrowed vocabulary count as evidence for a question that
    never actually used it.
    """
    retriever = _build_retriever()
    agent = RetrievalAgent(retriever, SafeAnswerEngine(), max_reformulations=2)
    result = agent.ask(_UNRELATED_QUESTION)
    assert result.result.refused is True
    assert result.result.cited_chunk_ids == []
    assert result.report.ok
    # It's not that reformulation did nothing -- it genuinely retrieved
    # different chunks on later passes. It just correctly never answered.
    retrieved_id_sets = {tuple(s.retrieved_ids) for s in result.steps}
    assert len(retrieved_id_sets) > 1


def test_expand_query_prefers_rare_terms_over_shared_boilerplate():
    """Regression test for a real bug found while building this: the first
    version of _expand_query picked the MOST common terms across the seed
    chunks. When several seed chunks share boilerplate language, the most
    frequent terms are exactly that shared boilerplate, not the one chunk
    that actually answers the question. Expansion must favor terms that are
    rare within the seed set (i.e. distinguish one candidate from the rest),
    not common ones."""
    retriever = _build_retriever()
    seed = retriever.top_k(_QUESTION, k=6, min_score=0.0)
    expanded = _expand_query(_QUESTION, seed)
    # "sabbatical" and "committee" appear only in the real target chunk
    # among the seed set; "please"/"note"/"company"/"policy"/"document"/
    # "work" are shared boilerplate across most seed chunks and must not
    # dominate the expansion even though they're individually more frequent.
    assert "sabbatical" in expanded or "committee" in expanded or "approval" in expanded


def test_loop_terminates_within_max_reformulations():
    """An agentic loop with no termination guarantee is not something this
    toolkit's own evidence standard would let ship -- confirm the step count
    is bounded as documented."""
    retriever = _build_retriever()
    agent = RetrievalAgent(retriever, SafeAnswerEngine(), max_reformulations=2)
    result = agent.ask(_UNRELATED_QUESTION)
    reformulate_steps = [s for s in result.steps if s.action == "reformulated"]
    assert len(reformulate_steps) <= 2


def test_reformulation_does_not_cite_a_coincidental_single_term_match():
    """The Phase 4 gap, closed: with the rank gate off on a reformulated
    pass (required for the test above to pass -- the loop's whole value is
    recovering an answer that ISN'T top-ranked), the only remaining defense
    against a weak, coincidental lexical match is the overlap's own
    strength. This uses the REAL fixtures/docs corpus (not the synthetic
    one above) and TF-IDF retrieval -- the exact combination that used to
    "recover" an answer to "Can I telecommute full time without needing
    anyone's sign-off?" by citing vacation_policy.md on the strength of one
    shared word, "full", with vacation_policy's "Full-time employees...".
    After requiring >=2 overlapping terms on a rank-untrusted pass
    (llm.py's _MIN_OVERLAP_TERMS_WITHOUT_RANK_TRUST), the loop correctly
    gives up instead."""
    from pathlib import Path

    from groundedask.chunker import load_corpus
    from groundedask.retriever import Retriever

    real_chunks = load_corpus(Path(__file__).parent.parent / "fixtures" / "docs")
    real_retriever = Retriever(real_chunks)
    agent = RetrievalAgent(real_retriever, SafeAnswerEngine(), max_reformulations=2)
    question = "Can I telecommute full time without needing anyone's sign-off?"
    result = agent.ask(question)
    assert result.result.refused is True
    assert result.result.cited_chunk_ids == []
    assert result.report.ok
    # Confirms this isn't passing by accident (e.g. reformulation finding
    # nothing at all) -- the loop really did retrieve vacation_policy.md on
    # the reformulated pass and still correctly declined to cite it.
    assert any(
        "vacation_policy.md#0" in s.retrieved_ids
        for s in result.steps
        if s.action == "reformulated"
    )
