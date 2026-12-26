"""A small web page and JSON API for asking questions.

    python -m groundedask.web --docs fixtures/docs      then open http://127.0.0.1:8010

Uses vector search when GROUNDEDASK_DATABASE_URL is set and keyword search
otherwise. Uses Gemini when GOOGLE_API_KEY is set; without a key it shows the
supporting passages instead of a written answer. For local use: it has no
login, listens on this machine only and answers only to local host names.

GROUNDEDASK_DAILY_LIMIT caps the questions per day, because each one can cost
a paid model call. GROUNDEDASK_HOSTS (comma separated) allows other host names.
"""
from __future__ import annotations

import argparse
import logging
import os
import threading
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .answering import Engine, GeminiEngine, QuoteEngine, ask
from .chunker import load_corpus, skipped_files

PAGE = Path(__file__).parent / "page.html"
LOCAL_HOSTS = ("127.0.0.1", "localhost")
log = logging.getLogger("groundedask")


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


class OneAtATime:
    """One database connection, so one search at a time. The slow model call is not part of it."""

    def __init__(self, retriever):
        self._retriever, self._lock = retriever, threading.Lock()

    def top_k(self, query: str, k: int = 4):
        with self._lock:
            return self._retriever.top_k(query, k=k)


class DailyLimit:
    """Counts in memory: a restart starts again at zero, and several copies count separately."""

    def __init__(self, limit: int | None):
        self._limit, self._lock, self._day, self._used = limit, threading.Lock(), None, 0

    def take(self) -> bool:
        with self._lock:
            if self._day != date.today():
                self._day, self._used = date.today(), 0
            if self._limit is not None and self._used >= self._limit:
                return False
            self._used += 1
            return True


def create_app(retriever, engine: Engine, texts: dict[str, str], mode: str = "", skipped: list[str] | None = None,
               daily_limit: int | None = None, hosts=LOCAL_HOSTS) -> FastAPI:
    app = FastAPI(title="GroundedAsk")
    # Without this, a website open in the same browser could point its own name at
    # 127.0.0.1 and read the documents (DNS rebinding).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
    search, limit = OneAtATime(retriever), DailyLimit(daily_limit)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/info")
    def info() -> dict:
        return {"mode": mode, "documents": sorted({cid.split("#")[0] for cid in texts}), "passages": len(texts),
                "skipped": skipped or []}

    @app.post("/ask")
    def ask_question(q: Question) -> dict:
        if not limit.take():
            raise HTTPException(429, "The limit of questions for today is reached. Please come back tomorrow.")
        try:
            answer = ask(q.question, search, engine)
        except Exception as exc:
            # The message can contain details of the request, so only the type goes out.
            log.error("question failed: %s: %s", type(exc).__name__, exc)
            raise HTTPException(502, f"The answer could not be generated ({type(exc).__name__}).") from exc
        return answer.to_dict()

    return app


def build(docs: Path) -> FastAPI:
    chunks = load_corpus(docs)
    if not chunks:
        raise SystemExit(f"No .md or .txt documents found in {docs}")
    has_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if os.environ.get("GROUNDEDASK_DATABASE_URL"):
        from .vectorstore import PgVectorStore

        store = PgVectorStore(collection=str(docs.resolve()))
        store.sync(chunks)
        retriever, search = store, "vector search"
    else:
        from .retriever import Retriever

        retriever, search = Retriever(chunks, min_score=0.0 if has_key else 0.05), "keyword search"
    engine = GeminiEngine() if has_key else QuoteEngine()
    mode = f"{search}, {engine.model if has_key else 'passages only (no API key)'}"
    skipped = skipped_files(docs)
    if skipped:
        print(f"Not searchable, only .md and .txt are read: {', '.join(skipped)}")
    hosts = [h.strip() for h in os.environ.get("GROUNDEDASK_HOSTS", "").split(",") if h.strip()]
    limit = os.environ.get("GROUNDEDASK_DAILY_LIMIT")
    return create_app(retriever, engine, {c.chunk_id: c.text for c in chunks}, mode, skipped,
                      int(limit) if limit else None, [*LOCAL_HOSTS, *hosts])


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(prog="groundedask.web")
    ap.add_argument("--docs", type=Path, default=Path("fixtures/docs"))
    ap.add_argument("--port", type=int, default=8010)
    args = ap.parse_args()
    uvicorn.run(build(args.docs), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
