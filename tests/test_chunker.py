"""Text that is in the folder must be findable, or the user must be told."""
from __future__ import annotations

from groundedask.chunker import chunk_document, load_corpus, skipped_files

LONG = " ".join(f"Rule {i} is about ordinary matters of the office." for i in range(200))


def test_a_document_without_empty_lines_is_still_cut_into_passages(tmp_path):
    (tmp_path / "a.md").write_text(LONG, encoding="utf-8")
    chunks = chunk_document(tmp_path / "a.md")
    assert len(chunks) > 10 and max(len(c.text) for c in chunks) <= 600
    assert " ".join(c.text for c in chunks) == LONG
    assert all(c.text.endswith(".") for c in chunks)


def test_text_without_sentences_or_spaces_is_cut_too(tmp_path):
    (tmp_path / "a.txt").write_text("word " * 500 + "x" * 1500, encoding="utf-8")
    chunks = chunk_document(tmp_path / "a.txt")
    assert max(len(c.text) for c in chunks) <= 600
    assert sum(c.text.count("x") for c in chunks) == 1500 and sum(c.text.count("word") for c in chunks) == 500


def test_subfolders_and_capital_endings_are_read_and_the_rest_is_reported(tmp_path):
    (tmp_path / "hr").mkdir()
    (tmp_path / ".git").mkdir()
    for name in ("a.md", "hr/a.md", "B.MD", "c.TXT", "hr/plan.pdf", ".git/x.md"):
        (tmp_path / name).write_text("The office opens at nine.", encoding="utf-8")
    ids = [c.chunk_id for c in load_corpus(tmp_path)]
    assert sorted(ids) == ["B.MD#0", "a.md#0", "c.TXT#0", "hr/a.md#0"]
    assert skipped_files(tmp_path) == ["hr/plan.pdf"]


def test_files_saved_by_windows_editors_keep_their_letters(tmp_path):
    text = "Die Kündigungsfrist beträgt 14 Tage."
    for name, encoding in (("a.txt", "cp1252"), ("b.txt", "utf-16"), ("c.txt", "utf-8-sig"), ("d.txt", "utf-8")):
        (tmp_path / name).write_bytes(text.encode(encoding))
    assert [c.text for c in load_corpus(tmp_path)] == [text] * 4


def test_a_nul_character_is_removed(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"The office\x00 opens at nine.")
    assert load_corpus(tmp_path)[0].text == "The office opens at nine."
