"""A small web page and JSON API for asking questions.

    python -m groundedask.web --docs fixtures/docs      then open http://127.0.0.1:8010

Uses vector search when GROUNDEDASK_DATABASE_URL is set and keyword search
otherwise. Uses Gemini when GOOGLE_API_KEY is set; without a key it shows the
supporting passages instead of a written answer. For local use: it has no
login and listens on this machine only.
"""
from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .answering import Engine, GeminiEngine, QuoteEngine, ask
from .chunker import load_corpus

PAGE = Path(__file__).parent / "page.html"


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(retriever, engine: Engine, texts: dict[str, str], mode: str = "") -> FastAPI:
    app = FastAPI(title="GroundedAsk")
    lock = threading.Lock()  # one database connection, so one question at a time

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/info")
    def info() -> dict:
        return {"mode": mode, "documents": sorted({cid.split("#")[0] for cid in texts}), "passages": len(texts)}

    @app.post("/ask")
    def ask_question(q: Question) -> dict:
        try:
            with lock:
                answer = ask(q.question, retriever, engine)
        except Exception as exc:
            # The message can contain details of the request, so only the type goes out.
            raise HTTPException(502, f"The answer could not be generated ({type(exc).__name__}).") from exc
        return {**answer.to_dict(), "passages": {cid: texts[cid] for cid in answer.retrieved if cid in texts}}

    return app


def build(docs: Path) -> FastAPI:
    chunks = load_corpus(docs)
    if not chunks:
        raise SystemExit(f"No .md or .txt documents found in {docs}")
    if os.environ.get("GROUNDEDASK_DATABASE_URL"):
        from .vectorstore import PgVectorStore

        store = PgVectorStore(collection=str(docs.resolve()))
        store.sync(chunks)
        retriever, search = store, "vector search"
    else:
        from .retriever import Retriever

        retriever, search = Retriever(chunks), "keyword search"
    has_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    engine = GeminiEngine() if has_key else QuoteEngine()
    mode = f"{search}, {engine.model if has_key else 'passages only (no API key)'}"
    return create_app(retriever, engine, {c.chunk_id: c.text for c in chunks}, mode)


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(prog="groundedask.web")
    ap.add_argument("--docs", type=Path, default=Path("fixtures/docs"))
    ap.add_argument("--port", type=int, default=8010)
    args = ap.parse_args()
    uvicorn.run(build(args.docs), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
