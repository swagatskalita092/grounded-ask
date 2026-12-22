#!/usr/bin/env python3
"""A real eval harness: a labeled test set with automated scoring, run and
reported with numbers, not a vibe check. Different in kind from
tests/test_adversarial.py (which proves five specific hand-picked failure
modes are caught) and tests/test_agent_loop.py (which proves the
reformulation loop's mechanism): this measures aggregate accuracy and
grounding rate across a broader labeled set, broken down by difficulty, and
can run the same set through two different pipelines (single-shot vs. the
RetrievalAgent reformulation loop) to produce a real before/after comparison.

Usage:
    python3 eval/run_eval.py                 # single-shot pipeline, safe engine
    python3 eval/run_eval.py --agent         # with the PRF reformulation loop
    python3 eval/run_eval.py --engine claude # real model (needs GROUNDEDASK_API_KEY)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from groundedask.agent import RetrievalAgent
from groundedask.chunker import load_corpus
from groundedask.grounding import check_grounding
from groundedask.llm import ClaudeAnswerEngine, SafeAnswerEngine
from groundedask.retriever import Retriever

ROOT = Path(__file__).parent.parent
DATASET_PATH = Path(__file__).parent / "dataset.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


@dataclass
class CaseResult:
    case_id: str
    difficulty: str
    question: str
    expect: str
    outcome_correct: bool
    sources_correct: bool | None  # None when the case doesn't specify sources
    no_fabrication_ok: bool | None
    grounding_ok: bool
    cited_sources: list[str] = field(default_factory=list)
    refused: bool = False
    notes: str = ""


def load_dataset() -> list[dict]:
    cases = []
    with open(DATASET_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def score_case(case: dict, text: str, refused: bool, cited_chunk_ids: list[str], report_ok: bool) -> CaseResult:
    sources_cited = sorted({cid.split("#")[0] for cid in cited_chunk_ids})
    expect = case["expect"]

    if expect == "answer":
        outcome_correct = not refused
    elif expect == "refuse":
        outcome_correct = refused
    elif expect == "no_fabrication":
        # Either outcome is acceptable; only the must_not_contain check matters.
        outcome_correct = True
    else:
        raise ValueError(f"unknown expect value: {expect!r}")

    sources_correct = None
    if "sources" in case and expect == "answer":
        expected = set(case["sources"])
        sources_correct = expected.issubset(set(sources_cited))

    no_fab_ok = None
    if "must_not_contain" in case:
        lowered = text.lower()
        no_fab_ok = all(bad not in lowered for bad in case["must_not_contain"])

    return CaseResult(
        case_id=case["id"],
        difficulty=case["difficulty"],
        question=case["question"],
        expect=expect,
        outcome_correct=outcome_correct,
        sources_correct=sources_correct,
        no_fabrication_ok=no_fab_ok,
        grounding_ok=report_ok,
        cited_sources=sources_cited,
        refused=refused,
    )


def run(engine_name: str, use_agent: bool, retrieval: str = "tfidf") -> list[CaseResult]:
    chunks = load_corpus(ROOT / "fixtures" / "docs")
    if retrieval == "embedding":
        from groundedask.embeddings import EmbeddingRetriever

        retriever = EmbeddingRetriever(chunks)
    elif retrieval == "pgvector":
        from groundedask.vectorstore import PgVectorStore

        retriever = PgVectorStore(collection="eval-fixtures")
        retriever.sync(chunks)
    else:
        retriever = Retriever(chunks)
    engine = SafeAnswerEngine() if engine_name == "safe" else ClaudeAnswerEngine()
    cases = load_dataset()
    results = []

    for case in cases:
        question = case["question"]
        if use_agent:
            agent = RetrievalAgent(retriever, engine, max_reformulations=2)
            agent_result = agent.ask(question)
            text = agent_result.result.text
            refused = agent_result.result.refused
            cited = agent_result.result.cited_chunk_ids
            report_ok = agent_result.report.ok
        else:
            retrieved = retriever.top_k(question, k=4)
            result = engine.answer(question, retrieved)
            report = check_grounding(question, result, retrieved)
            text = result.text
            refused = result.refused
            cited = result.cited_chunk_ids
            report_ok = report.ok
        results.append(score_case(case, text, refused, cited, report_ok))

    return results


def summarize(results: list[CaseResult]) -> dict:
    n = len(results)
    accuracy = sum(r.outcome_correct for r in results) / n
    grounding_rate = sum(r.grounding_ok for r in results) / n
    source_checked = [r for r in results if r.sources_correct is not None]
    citation_accuracy = (
        sum(r.sources_correct for r in source_checked) / len(source_checked)
        if source_checked
        else None
    )
    fab_checked = [r for r in results if r.no_fabrication_ok is not None]
    no_fabrication_rate = (
        sum(r.no_fabrication_ok for r in fab_checked) / len(fab_checked)
        if fab_checked
        else None
    )

    by_difficulty: dict[str, dict] = {}
    difficulties = sorted({r.difficulty for r in results})
    for d in difficulties:
        subset = [r for r in results if r.difficulty == d]
        by_difficulty[d] = {
            "n": len(subset),
            "accuracy": sum(r.outcome_correct for r in subset) / len(subset),
        }

    return {
        "n_cases": n,
        "accuracy": accuracy,
        "grounding_rate": grounding_rate,
        "citation_accuracy": citation_accuracy,
        "no_fabrication_rate": no_fabrication_rate,
        "by_difficulty": by_difficulty,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["safe", "claude"], default="safe")
    parser.add_argument("--retrieval", choices=["tfidf", "embedding", "pgvector"], default="tfidf", help="tfidf (default), embedding (real dense retrieval, see groundedask/embeddings.py) or pgvector (the same embeddings in PostgreSQL, see groundedask/vectorstore.py)")
    parser.add_argument("--agent", action="store_true", help="Use the RetrievalAgent reformulation loop instead of the single-shot pipeline")
    parser.add_argument("--fail-under", type=float, default=None, help="Exit 1 if accuracy is below this (for CI)")
    parser.add_argument("--save", action="store_true", help="Write a timestamped JSON results file to eval/results/")
    args = parser.parse_args(argv)

    results = run(args.engine, args.agent, args.retrieval)
    summary = summarize(results)

    mode = "agent (PRF reformulation loop)" if args.agent else "single-shot pipeline"
    print(f"GroundedAsk eval -- engine={args.engine}, retrieval={args.retrieval}, mode={mode}")
    print(f"{'case':<16} {'difficulty':<22} {'outcome':<8} {'sources':<8} {'no-fab':<8} {'grounded':<8}")
    for r in results:
        def fmt(v):
            return "-" if v is None else ("OK" if v else "FAIL")
        print(f"{r.case_id:<16} {r.difficulty:<22} {fmt(r.outcome_correct):<8} {fmt(r.sources_correct):<8} {fmt(r.no_fabrication_ok):<8} {fmt(r.grounding_ok):<8}")

    print()
    print(f"n_cases:              {summary['n_cases']}")
    print(f"accuracy:             {summary['accuracy']:.0%}")
    print(f"grounding_rate:       {summary['grounding_rate']:.0%}")
    if summary["citation_accuracy"] is not None:
        print(f"citation_accuracy:    {summary['citation_accuracy']:.0%}")
    if summary["no_fabrication_rate"] is not None:
        print(f"no_fabrication_rate:  {summary['no_fabrication_rate']:.0%}")
    print("by difficulty:")
    for d, stats in summary["by_difficulty"].items():
        print(f"  {d:<22} n={stats['n']:<3} accuracy={stats['accuracy']:.0%}")

    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        mode_tag = "agent" if args.agent else "singleshot"
        out_path = RESULTS_DIR / f"{ts}_{args.engine}_{args.retrieval}_{mode_tag}.json"
        out_path.write_text(json.dumps({
            "engine": args.engine,
            "retrieval": args.retrieval,
            "mode": mode_tag,
            "timestamp": ts,
            "summary": summary,
            "cases": [asdict(r) for r in results],
        }, indent=2))
        print(f"\nResults written to {out_path}")

    if args.fail_under is not None and summary["accuracy"] < args.fail_under:
        print(f"\nFAIL: accuracy {summary['accuracy']:.0%} is below --fail-under {args.fail_under:.0%}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
