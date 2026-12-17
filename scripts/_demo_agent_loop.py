#!/usr/bin/env python3
"""Not part of the test suite. This is the exact derivation script used to
build the synthetic fixture in tests/test_agent_loop.py -- kept so the
numbers in that test aren't just asserted, they're reproducible. Run it to
see the real retrieval scores that justify why the fixture is shaped the
way it is: the target chunk scores below the single-shot top-k cutoff, but
is reachable by a relaxed seed pass, and no distractor has genuine lexical
support for the test question.

    python3 scripts/_demo_agent_loop.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from groundedask.agent import RetrievalAgent
from groundedask.chunker import Chunk
from groundedask.llm import SafeAnswerEngine
from groundedask.retriever import Retriever
from tests.test_agent_loop import (
    _QUESTION,
    _UNRELATED_QUESTION,
    _build_retriever,
)


def main() -> None:
    retriever = _build_retriever()

    print("--- pass 1 (k=4, min_score=0.05), the single-shot cutoff ---")
    for sc in retriever.top_k(_QUESTION, k=4):
        print(f"  {sc.chunk.chunk_id:<14} {sc.score:.4f}")

    print("\n--- seed pass (k=6, min_score=0.0), what reformulation can see ---")
    for sc in retriever.top_k(_QUESTION, k=6, min_score=0.0):
        print(f"  {sc.chunk.chunk_id:<14} {sc.score:.4f}")

    print("\n--- baseline (no reformulation) vs. agent loop ---")
    for max_ref, label in [(0, "single-shot baseline"), (2, "with PRF loop")]:
        agent = RetrievalAgent(retriever, SafeAnswerEngine(), max_reformulations=max_ref)
        result = agent.ask(_QUESTION)
        print(f"\n{label}:")
        print(f"  refused={result.result.refused} cited={result.result.cited_chunk_ids}")
        for step in result.steps:
            print(f"    {step.action:<14} -> {step.retrieved_ids}")

    print("\n--- anti-tautology check: a genuinely ungrounded question ---")
    agent = RetrievalAgent(retriever, SafeAnswerEngine(), max_reformulations=2)
    result = agent.ask(_UNRELATED_QUESTION)
    print(f"  refused={result.result.refused} cited={result.result.cited_chunk_ids}")
    for step in result.steps:
        print(f"    {step.action:<14} -> {step.retrieved_ids}")


if __name__ == "__main__":
    main()
