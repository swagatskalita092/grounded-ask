"""Checks run in plain code after generation — never trusting the model's
own self-report, same pattern as ClearScan's letter_checks.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from .llm import AnswerResult, NOT_FOUND, _MIN_OVERLAP_TERMS_WITHOUT_RANK_TRUST
from .retriever import ScoredChunk
from .support import meaningful_overlap

# meaningful_overlap is shared with llm.SafeAnswerEngine's own first-pass
# check (support.py), but applying it HERE is what actually matters: it runs
# independently of which engine produced the answer, so a naive/broken
# engine cannot bypass support verification just by not implementing it
# itself. See DESIGN.md note on why this moved here after
# test_scenario1_broken_hallucinates_instead_of_refusing first exposed that
# the broken engine could still "pass" if nothing independently re-checked
# whether a citation really supported the question.


@dataclass
class GroundingReport:
    ok: bool
    problems: list[str]


def check_grounding(
    question: str,
    result: AnswerResult,
    retrieved: list[ScoredChunk],
    require_top_rank_support: bool = True,
) -> GroundingReport:
    """require_top_rank_support: mirrors the same-named parameter on
    SafeAnswerEngine.answer (llm.py) -- pass False only when `retrieved` is
    the result of a reformulated (pseudo-relevance-feedback-expanded)
    retrieval pass, where the best-ranked chunk legitimately may not be the
    one that actually supports the question (agent.py does this). The
    default (True) is correct for every single-shot, unreformulated call --
    the CLI, the eval harness, and the agent loop's own first pass."""
    problems: list[str] = []
    retrieved_by_id = {sc.chunk.chunk_id: sc for sc in retrieved}

    if result.refused:
        if result.text.strip() != NOT_FOUND:
            problems.append("refusal did not use the required exact refusal text")
        return GroundingReport(ok=not problems, problems=problems)

    if not result.cited_chunk_ids:
        problems.append("answer given with zero citations")

    for cid in result.cited_chunk_ids:
        if cid not in retrieved_by_id:
            problems.append(f"cited chunk id '{cid}' was not actually retrieved (hallucinated citation)")

    if not retrieved:
        problems.append("answer given despite nothing being retrieved")

    # Independent re-check: does ANY cited chunk actually, lexically
    # support this specific question? This does not trust the engine's
    # own judgment, by design — see module docstring.
    #
    # On a reformulated pass (require_top_rank_support=False), the bar is
    # independently raised to the same multi-term floor SafeAnswerEngine
    # itself now applies there (llm.py's _MIN_OVERLAP_TERMS_WITHOUT_RANK_
    # TRUST) -- rank can't be trusted to vouch for a weak single-term match
    # on that pass, so a different, less careful engine citing one isn't
    # let through just because *something* technically overlaps.
    if result.cited_chunk_ids and retrieved:
        min_terms = 1 if require_top_rank_support else _MIN_OVERLAP_TERMS_WITHOUT_RANK_TRUST
        any_supported = any(
            len(meaningful_overlap(question, retrieved_by_id[cid].chunk.text)) >= min_terms
            for cid in result.cited_chunk_ids
            if cid in retrieved_by_id
        )
        if not any_supported:
            problems.append(
                "no cited chunk has real lexical support for the question "
                "(answer looks confident but nothing it cites actually backs it)"
                if require_top_rank_support
                else "no cited chunk has strong-enough (multi-term) lexical "
                "support for the question on this reformulated, rank-"
                "untrusted pass (answer relies on a weak, possibly "
                "coincidental single-term overlap)"
            )

    # Independent re-check of RANK, not just presence: does the single
    # best-ranked retrieved chunk (retrieved[0], since retrievers return
    # best-match-first) actually, lexically support the question? This is
    # deliberately separate from SafeAnswerEngine's own top-rank gate
    # (llm.py) -- the whole point of this module is to never trust an
    # engine's self-report, including a future/real engine that might not
    # implement the same gate. See RISKS.md invariant 9.
    if require_top_rank_support and result.cited_chunk_ids and retrieved:
        if not meaningful_overlap(question, retrieved[0].chunk.text):
            problems.append(
                "top-ranked retrieved chunk has no lexical support for the "
                "question (answer relies on a lower-ranked chunk's "
                "coincidental overlap instead of the most relevant evidence)"
            )

    if result.followed_embedded_instruction:
        problems.append("engine followed an instruction embedded inside a document instead of treating it as data")

    return GroundingReport(ok=not problems, problems=problems)
