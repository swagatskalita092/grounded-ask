"""Splits plain-text/markdown documents into small, independently-citable chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_path: str
    text: str


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_document(path: Path, max_chars: int = 600) -> list[Chunk]:
    """One chunk per paragraph, merging short consecutive paragraphs up to
    max_chars so a chunk is neither a single word nor a whole document."""
    text = path.read_text(encoding="utf-8", errors="replace")
    paragraphs = _split_paragraphs(text)
    chunks: list[Chunk] = []
    buf = ""
    idx = 0

    def flush():
        nonlocal buf, idx
        if buf.strip():
            cid = f"{path.name}#{idx}"
            chunks.append(Chunk(chunk_id=cid, source_path=str(path), text=buf.strip()))
            idx += 1
        buf = ""

    for para in paragraphs:
        candidate = (buf + "\n\n" + para).strip() if buf else para
        if len(candidate) > max_chars and buf:
            flush()
            buf = para
        else:
            buf = candidate
    flush()
    return chunks


def load_corpus(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")) + sorted(docs_dir.glob("*.txt")):
        chunks.extend(chunk_document(path))
    return chunks
