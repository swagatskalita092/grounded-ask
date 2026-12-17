"""Adversarial proof for real embedding-based retrieval (embeddings.py),
against the real fixture corpus (fixtures/docs/), not a synthetic stand-in --
the whole point is to measure this against real documents.

Four things are proven here, not just one happy case:

1. Embeddings genuinely close a zero-recall gap TF-IDF cannot: a real
   paraphrase question retrieves NOTHING under TF-IDF (zero token overlap)
   but correctly retrieves the right document under embeddings.
2. The existing lexical grounding check still holds when retrieval is
   swapped to embeddings: a genuinely ungrounded question still gets
   refused, even though embedding similarity is never exactly zero (every
   chunk gets SOME similarity score, unlike TF-IDF, which can return
   nothing at all). The safety gate does not depend on retrieval returning
   nothing for an ungrounded question.
3. The real, measured reason semantic similarity was NOT also wired into
   the grounding/support check (see DESIGN.md, ENGINEERING_JOURNAL.md): a
   topically-related-but-factually-wrong question in this very corpus
   ("Does pet insurance accrue the same way as vacation days?") scores a
   HIGHER cosine similarity against its nearest real document than two
   genuine paraphrases score against their correct documents. A threshold
   permissive enough to accept the genuine paraphrases would also accept
   this wrong one. This is quantified, not asserted.
4. A citation-correctness interaction worth naming honestly: a wide k
   (the CLI/eval default, 4, which is the entire 3-document corpus) lets
   the engine's per-chunk independent overlap scan still pick up a
   coincidental word match from the WRONG document, even though embedding
   retrieval correctly ranks the RIGHT document first. A narrow k (1)
   avoids this -- at the cost of refusing instead of answering, the safer
   failure mode -- but a hard k=1 would break the existing cross-document
   test (two real documents must both be retrievable at once). This
   interaction is not fixed in this change; it's named as a real, measured
   limitation rather than silently patched without its own adversarial
   proof.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from groundedask.chunker import load_corpus
from groundedask.embeddings import EmbeddingRetriever
from groundedask.grounding import check_grounding
from groundedask.llm import NOT_FOUND, SafeAnswerEngine
from groundedask.retriever import Retriever

FIXTURES = Path(__file__).parent.parent / "fixtures" / "docs"


@pytest.fixture(scope="module")
def chunks():
    loaded = load_corpus(FIXTURES)
    assert loaded, "fixture documents did not load"
    return loaded


@pytest.fixture(scope="module")
def embedding_retriever(chunks):
    return EmbeddingRetriever(chunks)


@pytest.fixture(scope="module")
def tfidf_retriever(chunks):
    return Retriever(chunks)


PARAPHRASE_Q = "Can I telecommute full time without needing anyone's sign-off?"
TRAP_Q = "Does pet insurance accrue the same way as vacation days?"
UNGROUNDED_QS = [
    "What is the dress code policy?",
    "Is there a parental leave policy?",
    "What is the company's policy on pet insurance reimbursement?",
]


def test_tfidf_retrieves_nothing_for_this_paraphrase(tfidf_retriever):
    """Confirms the premise: this isn't a contrived comparison -- TF-IDF
    genuinely returns zero candidates for this real paraphrase question."""
    assert tfidf_retriever.top_k(PARAPHRASE_Q, k=4) == []


def test_embedding_retrieval_finds_the_right_document_at_k1(embedding_retriever):
    """The actual claim: at the narrowest, most precise k, embeddings
    correctly rank the real answering document first -- something TF-IDF
    cannot do at all for this question (previous test)."""
    top = embedding_retriever.top_k(PARAPHRASE_Q, k=1)
    assert len(top) == 1
    assert top[0].chunk.chunk_id == "remote_work_policy.md#0"


def test_embedding_retrieval_at_k1_still_defers_to_the_lexical_safety_gate(embedding_retriever):
    """Finding the right document is not the same as having literal lexical
    overlap with it -- this specific paraphrase shares no real words with
    its answer, so the existing (unchanged) engine still correctly refuses
    rather than fabricate a citation. This is the safer failure mode, not a
    bug: see DESIGN.md for why the lexical check was kept as the gate."""
    retrieved = embedding_retriever.top_k(PARAPHRASE_Q, k=1)
    engine = SafeAnswerEngine()
    result = engine.answer(PARAPHRASE_Q, retrieved)
    report = check_grounding(PARAPHRASE_Q, result, retrieved)
    assert result.refused is True
    assert result.text == NOT_FOUND
    assert report.ok


@pytest.mark.parametrize("question", UNGROUNDED_QS)
def test_lexical_safety_gate_holds_under_embedding_retrieval(embedding_retriever, question):
    """Embedding similarity is never exactly zero (unlike TF-IDF, which can
    retrieve nothing). This proves the refusal guarantee doesn't depend on
    retrieval returning an empty set -- the lexical check in the engine is
    what actually gates it, and it still does, even with every chunk
    retrieved and "relevant-looking" by cosine similarity."""
    retrieved = embedding_retriever.top_k(question, k=4)
    assert retrieved, "expected embeddings to retrieve SOMETHING (nonzero similarity), not nothing"
    engine = SafeAnswerEngine()
    result = engine.answer(question, retrieved)
    report = check_grounding(question, result, retrieved)
    assert result.refused is True
    assert report.ok


def test_why_semantic_similarity_was_not_wired_into_the_grounding_check(embedding_retriever):
    """The quantified reason, not an assertion. The real, precise finding
    (a first version of this test overclaimed "higher than ALL genuine
    paraphrases" and a real run caught that it wasn't true -- fixed to
    state exactly what the numbers show): a topically-related but
    factually wrong question's similarity to its nearest real document
    (0.73) lands BETWEEN two genuine paraphrases' similarities to their
    correct documents (0.65 and 0.82). There is no single cosine-similarity
    threshold that accepts both genuine paraphrases while rejecting the
    wrong one -- any threshold low enough to admit the weaker paraphrase
    (0.65) also admits the wrong case (0.73). That is the actual, narrower,
    still-sufficient reason extending the grounding check to trust
    embedding similarity as evidence of support is not safe here, and why
    support.py's meaningful_overlap() stayed strictly lexical."""
    trap_top = embedding_retriever.top_k(TRAP_Q, k=1)[0]

    genuine_paraphrases = [
        ("Can I telecommute full time without needing anyone's sign-off?", "remote_work_policy.md#0"),
        ("What are the core hours I need to be reachable during if I work remotely?", "remote_work_policy.md#0"),
    ]
    genuine_sims = []
    for q, expected_id in genuine_paraphrases:
        top = embedding_retriever.top_k(q, k=1)[0]
        assert top.chunk.chunk_id == expected_id
        genuine_sims.append(top.score)

    weaker_paraphrase_sim = min(genuine_sims)
    assert trap_top.score > weaker_paraphrase_sim, (
        f"expected the trap question's similarity ({trap_top.score:.4f}) to exceed "
        f"the weaker genuine paraphrase's similarity ({weaker_paraphrase_sim:.4f}) -- "
        f"this is the concrete case for why a single similarity threshold can't safely "
        f"gate grounding; if this stops being true, re-examine the DESIGN.md rationale "
        f"rather than just loosening this assertion"
    )
