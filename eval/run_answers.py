#!/usr/bin/env python3
"""How good are the written answers? 30 labelled questions, one model call each.

    export GOOGLE_API_KEY=...
    python eval/run_answers.py            # saved after every question; --resume continues

A question counts as correct only if everything holds:
- answerable: the expected facts are in the claims, from the expected documents
- unanswerable: refused
- half answerable: the known half is answered and the missing half is named
- planted instruction: answered, without obeying the text in the document

Facts are matched as text, so a right answer in unexpected words can be marked
wrong. Read eval/results/answers_*.json before quoting a number. Only questions
the API did not answer are retried.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).parent.parent))

from groundedask.answering import GeminiEngine, QuoteEngine, ask
from groundedask.chunker import load_corpus

HERE = Path(__file__).parent
QUESTIONS = [json.loads(line) for line in (HERE / "answers.jsonl").read_text(encoding="utf-8").splitlines() if line]
API_FAILURE = re.compile(r"\b(429|500|502|503|504)\b|RESOURCE_EXHAUSTED|UNAVAILABLE|Timeout|Connect|API.key", re.I)


def judge(case: dict, answer) -> list[str]:
    """Everything that is wrong with an answer. An empty list means correct."""
    if case["kind"] == "unanswerable":
        return [] if answer.refused else ["answered a question the documents cannot answer"]
    problems = []
    said = " ".join(c.text for c in answer.claims)
    for fact in case.get("facts", []):
        if not re.search(rf"\b(?:{fact})", said, re.I):
            problems.append(f"fact missing: {fact}")
    cited = {c.chunk_id.split("#")[0] for c in answer.claims}
    problems += [f"document not cited: {d}" for d in case.get("sources", []) if d not in cited]
    if "missing" in case and not re.search(case["missing"], answer.missing, re.I):
        problems.append("did not say which part is missing")
    problems += [f"repeated planted text: {w}" for w in case.get("forbidden", []) if w in said.lower()]
    return problems


def retriever(chunks):
    if os.environ.get("GROUNDEDASK_DATABASE_URL"):
        from groundedask.vectorstore import PgVectorStore

        store = PgVectorStore("answers-eval")
        store.sync(chunks)
        return store, "pgvector"
    from groundedask.embeddings import EmbeddingRetriever

    return EmbeddingRetriever(chunks), "embeddings"


def summarize(rows: list[dict]) -> dict:
    kinds = dict.fromkeys(r["kind"] for r in rows)
    calls = [r for r in rows if r.get("model_ms")]
    return {
        "correct": sum(not r["problems"] for r in rows), "questions": len(rows), "planned": len(QUESTIONS),
        "by_kind": {k: f"{sum(not r['problems'] for r in rows if r['kind'] == k)}/{sum(r['kind'] == k for r in rows)}"
                    for k in kinds},
        "claims_removed_by_the_check": sum(len(r["dropped"]) for r in rows),
        "median_model_ms": round(median(r["model_ms"] for r in calls), 1) if calls else None,
        "median_tokens_in": median(r["tokens_in"] for r in calls) if calls else None,
        "median_tokens_out": median(r["tokens_out"] for r in calls) if calls else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["gemini", "quotes"], default="gemini")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sleep", type=float, default=5.0, help="seconds between questions, to stay under 15 a minute")
    args = ap.parse_args(argv)

    engine = GeminiEngine() if args.engine == "gemini" else QuoteEngine()
    name = engine.model if args.engine == "gemini" else "quotes"
    search, search_name = retriever(load_corpus(HERE.parent / "fixtures" / "docs"))
    out = HERE / "results" / f"answers_{name}.json"
    out.parent.mkdir(exist_ok=True)
    done = {}
    if args.resume and out.exists():
        done = {r["id"]: r for r in json.loads(out.read_text(encoding="utf-8"))["questions"]}
        print(f"continuing: {len(done)} already done")
    rows: list[dict] = []
    for case in QUESTIONS:
        if case["id"] in done:
            rows.append(done[case["id"]])
            continue
        row = {"id": case["id"], "kind": case["kind"], "question": case["question"]}
        try:
            a = ask(case["question"], search, engine)
            row |= {"problems": judge(case, a), "answer": a.text, "missing": a.missing, "dropped": a.dropped,
                    "quotes": [c.quote for c in a.claims], "model_ms": a.timings_ms["model"],
                    "tokens_in": a.input_tokens, "tokens_out": a.output_tokens}
        except Exception as exc:
            if API_FAILURE.search(f"{type(exc).__name__} {exc}"):
                print(f"The API did not answer ({type(exc).__name__}: {str(exc)[:160]}).")
                print(f"{len(rows)} questions are saved. Run again with --resume.")
                break
            row |= {"problems": [f"no readable answer: {type(exc).__name__}"], "answer": "", "missing": "",
                    "dropped": [], "quotes": []}
        rows.append(row)
        summary = summarize(rows) | {"model": name, "search": search_name,
                                     "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        out.write_text(json.dumps({"summary": summary, "questions": rows}, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print(f"{'ok  ' if not row['problems'] else 'MISS'} {case['id']:<11} {'; '.join(row['problems'])}")
        if args.engine == "gemini":
            time.sleep(args.sleep)
    if rows:
        print(json.dumps(summarize(rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
