"""Splits plain-text/markdown documents into small, independently-citable chunks."""
from __future__ import annotations

import codecs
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


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Cut a paragraph that is too long, between sentences where possible.

    The embedding model reads only the first 512 tokens of a chunk and ignores
    the rest without an error, so a long chunk has text that no search finds.
    """
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 1, max_chars + 1)
            cut = cut if cut > 0 else max_chars
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].lstrip()
        if pieces and len(pieces[-1]) + 1 + len(sentence) <= max_chars:
            pieces[-1] += " " + sentence
        elif sentence:
            pieces.append(sentence)
    return pieces


def read_text(path: Path) -> str:
    """Decode what Windows and Linux editors write, instead of replacing letters."""
    raw = path.read_bytes()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = raw.decode("utf-16", errors="replace")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    # PostgreSQL cannot store a NUL character.
    return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")


def chunk_document(path: Path, max_chars: int = 600, name: str | None = None) -> list[Chunk]:
    """One chunk per paragraph, merging short consecutive paragraphs up to
    max_chars and cutting longer ones, so a chunk is neither a single word nor
    a whole document. `name` is the start of the chunk ids."""
    paragraphs = [piece for p in _split_paragraphs(read_text(path)) for piece in _split_long(p, max_chars)]
    name = name or path.name
    chunks: list[Chunk] = []
    buf = ""
    idx = 0

    def flush():
        nonlocal buf, idx
        if buf.strip():
            cid = f"{name}#{idx}"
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


def _files(docs_dir: Path) -> list[tuple[str, Path]]:
    """Every file below the folder with its relative name. Hidden files and folders are left out."""
    found = ((path.relative_to(docs_dir), path) for path in docs_dir.rglob("*") if path.is_file())
    return sorted((rel.as_posix(), path) for rel, path in found if not any(p.startswith(".") for p in rel.parts))


def _is_text(path: Path) -> bool:
    return path.suffix.lower() in (".md", ".txt")


def load_corpus(docs_dir: Path) -> list[Chunk]:
    """All .md and .txt files, also in subfolders."""
    return [c for name, path in _files(docs_dir) if _is_text(path) for c in chunk_document(path, name=name)]


def skipped_files(docs_dir: Path) -> list[str]:
    """Files that cannot be searched. A user must see them: "not found" would otherwise look like an answer."""
    return [name for name, path in _files(docs_dir) if not _is_text(path)]
