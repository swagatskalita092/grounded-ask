from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .chunker import load_corpus
from .grounding import check_grounding
from .llm import ClaudeAnswerEngine, SafeAnswerEngine
from .retriever import Retriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="groundedask")
    parser.add_argument("question", help="The question to ask")
    parser.add_argument("--docs", default="fixtures/docs", help="Folder of .md/.txt documents")
    parser.add_argument("--engine", choices=["safe", "claude"], default="safe")
    parser.add_argument("--k", type=int, default=4, help="Top-k chunks to retrieve")
    args = parser.parse_args(argv)

    chunks = load_corpus(Path(args.docs))
    if not chunks:
        print(f"No .md/.txt documents found in {args.docs}", file=sys.stderr)
        return 1

    retriever = Retriever(chunks)
    retrieved = retriever.top_k(args.question, k=args.k)

    engine = SafeAnswerEngine() if args.engine == "safe" else ClaudeAnswerEngine()
    result = engine.answer(args.question, retrieved)
    report = check_grounding(args.question, result, retrieved)

    print(result.text)
    if result.cited_chunk_ids:
        print(f"\nCited: {', '.join(result.cited_chunk_ids)}")
    if not report.ok:
        print("\n[grounding check FAILED]", file=sys.stderr)
        for p in report.problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
