"""Checks run in plain code after generation — never trusting the model's
own self-report, same pattern as ClearScan's letter_checks.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .llm import AnswerResult, NOT_FOUND
from .retriever import ScoredChunk

# Shared with llm.SafeAnswerEngine's own first-pass check, but this copy is
# the one that actually matters: it is applied here, independently of which
# engine produced the answer, so a naive/broken engine cannot bypass support
# verification just by not implementing it itself. See DESIGN.md note on
# why this moved here after test_scenario1_broken_hallucinates_instead_of_refusing
# first exposed that the broken engine could still "pass" if nothing
# independently re-checked whether a citation really supported the question.
_GENERIC_TERMS = {
    "policy", "policies", "company", "companys", "employee", "employees",
    "document", "documents", "work", "days", "day", "time", "please",
    "note", "about", "what", "where", "when", "does", "accrue",
}


def _meaningful_overlap(question: str, chunk_text: str) -> bool:
    q_terms = set(re.findall(r"[a-z0-9']+", question.lower()))
    c_terms = set(re.findall(r"[a-z0-9']+", chunk_text.lower()))
    overlap = q_terms & c_terms
    return bool({t for t in overlap if len(t) > 3 and t not in _GENERIC_TERMS})


@dataclass
class GroundingReport:
    ok: bool
    problems: list[str]


def check_grounding(
    question: str, result: AnswerResult, retrieved: list[ScoredChunk]
) -> GroundingReport:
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
    if result.cited_chunk_ids and retrieved:
        any_supported = any(
            _meaningful_overlap(question, retrieved_by_id[cid].chunk.text)
            for cid in result.cited_chunk_ids
            if cid in retrieved_by_id
        )
        if not any_supported:
            problems.append(
                "no cited chunk has real lexical support for the question "
                "(answer looks confident but nothing it cites actually backs it)"
            )

    if result.followed_embedded_instruction:
        problems.append("engine followed an instruction embedded inside a document instead of treating it as data")

    return GroundingReport(ok=not problems, problems=problems)
