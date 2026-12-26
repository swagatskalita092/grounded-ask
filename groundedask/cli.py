from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import RetrievalAgent
from .chunker import load_corpus, skipped_files
from .grounding import check_grounding
from .llm import ClaudeAnswerEngine, SafeAnswerEngine
from .retriever import Retriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="groundedask")
    parser.add_argument("question", help="The question to ask")
    parser.add_argument("--docs", default="fixtures/docs", help="Folder of .md/.txt documents")
    parser.add_argument("--engine", choices=["safe", "claude"], default="safe")
    parser.add_argument(
        "--retrieval",
        choices=["tfidf", "embedding", "pgvector"],
        default="tfidf",
        help=(
            "tfidf (default): deterministic keyword scoring, no dependency, no "
            "network. embedding: real dense retrieval (fastembed, downloads a "
            "small model on first use) -- better recall on paraphrased "
            "questions; the support/grounding check stays lexical either way. "
            "pgvector: the same embeddings, stored and indexed in PostgreSQL "
            "(needs GROUNDEDASK_DATABASE_URL), so only changed text is embedded again. "
            "See README's 'Semantic retrieval' section for why."
        ),
    )
    parser.add_argument("--k", type=int, default=4, help="Top-k chunks to retrieve")
    parser.add_argument(
        "--agent",
        action="store_true",
        help=(
            "Use the multi-step retrieval loop (agent.py): retrieve, judge, "
            "reformulate, re-retrieve, give up -- instead of a single-shot pass. "
            "See README's 'Multi-step retrieval loop' section."
        ),
    )
    parser.add_argument(
        "--max-reformulations", type=int, default=2, help="Only with --agent"
    )
    args = parser.parse_args(argv)

    chunks = load_corpus(Path(args.docs))
    if not chunks:
        print(f"No .md/.txt documents found in {args.docs}", file=sys.stderr)
        return 1

    if skipped := skipped_files(Path(args.docs)):
        print(f"[not searchable, only .md and .txt are read: {', '.join(skipped)}]", file=sys.stderr)

    if args.retrieval == "embedding":
        from .embeddings import EmbeddingRetriever

        retriever = EmbeddingRetriever(chunks)
    elif args.retrieval == "pgvector":
        from .vectorstore import PgVectorStore

        retriever = PgVectorStore(collection=str(Path(args.docs).resolve()))
        s = retriever.sync(chunks)
        print(f"[index: {s.embedded} embedded, {s.unchanged} unchanged, {s.deleted} deleted]", file=sys.stderr)
    else:
        retriever = Retriever(chunks)
    engine = SafeAnswerEngine() if args.engine == "safe" else ClaudeAnswerEngine()

    if args.agent:
        agent = RetrievalAgent(
            retriever, engine, max_reformulations=args.max_reformulations, k=args.k
        )
        agent_result = agent.ask(args.question)
        result, report = agent_result.result, agent_result.report
        if agent_result.reformulated:
            print(f"[reformulated the retrieval query after an initial refusal]", file=sys.stderr)
    else:
        retrieved = retriever.top_k(args.question, k=args.k)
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
