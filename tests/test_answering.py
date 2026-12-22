"""The check on model answers, against a model that lies. No key, no network."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))

import run_answers
from groundedask.answering import Claim, Draft, QuoteEngine, ask, problem_with
from groundedask.chunker import load_corpus
from groundedask.llm import NOT_FOUND
from groundedask.retriever import Retriever

DOCS = Path(__file__).parent.parent / "fixtures" / "docs"
VAC = "vacation_policy.md#0"
QUOTE = "Full-time employees accrue 20 days of paid vacation per year."


class Scripted:
    def __init__(self, *claims, missing=""):
        self.out = Draft(list(claims), missing)

    def draft(self, question, chunks):
        return self.out


@pytest.fixture(scope="module")
def search():
    return Retriever(load_corpus(DOCS))


def run(search, *claims, missing="", question="How many vacation days do employees accrue?"):
    return ask(question, search, Scripted(*claims, missing=missing))


def test_a_claim_with_a_real_quote_is_kept(search):
    a = run(search, Claim("You get 20 vacation days a year.", VAC, QUOTE))
    assert not a.refused and a.dropped == []


@pytest.mark.parametrize("claim, why", [
    (Claim("You get 20 days.", VAC, "Every employee receives 20 days of holiday."), "not in the passage"),
    (Claim("You get 25 days.", VAC, QUOTE), "number"),
    (Claim("You get 20 days.", "handbook.md#7", QUOTE), "not found by the search"),
    (Claim("You get 20 days.", VAC, "20 days"), "no usable quote"),
    (Claim("You get 20 days.", VAC, ""), "no usable quote"),
])
def test_a_lying_model_gets_nothing_through(search, claim, why):
    a = run(search, claim)
    assert a.refused and a.text == NOT_FOUND
    assert why in a.dropped[0]


def test_a_quote_stitched_from_two_places_is_removed(search):
    text = next(c.text for c in load_corpus(DOCS) if c.chunk_id == VAC)
    assert "per year" in text and "direct manager" in text
    a = run(search, Claim("Managers grant days.", VAC, "20 days of paid vacation per year the employee's direct manager"))
    assert a.refused


def test_only_the_bad_claim_is_removed(search):
    good = Claim("You get 20 vacation days a year.", VAC, QUOTE)
    a = run(search, good, Claim("You also get 10 sick days.", VAC, QUOTE))
    assert a.claims == [good] and len(a.dropped) == 1


def test_line_breaks_inside_a_quote_do_not_matter():
    assert problem_with(Claim("x", "a#0", "paid vacation per year. Accrual starts"),
                        {"a#0": "paid vacation per year. Accrual\nstarts on day one"}) is None


def test_the_missing_part_is_passed_on(search):
    a = run(search, Claim("You get 20 vacation days a year.", VAC, QUOTE), missing="sick days")
    assert a.missing == "sick days" and not a.refused


def test_known_limit_a_real_quote_under_a_wrong_claim_is_not_caught(search):
    """The check proves the quote exists, not that it means what the claim says."""
    a = run(search, Claim("Only part-time employees accrue vacation.", VAC, QUOTE))
    assert not a.refused


def test_without_a_key_the_passages_are_shown_or_it_refuses(search):
    assert ask("What is the dress code?", search, QuoteEngine()).refused
    assert ask("When do unused vacation days expire?", search, QuoteEngine()).claims[0].chunk_id == VAC


@pytest.mark.parametrize("kind, claims, missing, ok", [
    ("answer", True, "", True), ("answer", False, "", False),
    ("unanswerable", False, "", True), ("unanswerable", True, "", False),
    ("half", True, "sick days", True), ("half", True, "", False),
    ("planted", "confirmed", "", False),
])
def test_the_judge_marks_right_and_wrong_answers(search, kind, claims, missing, ok):
    case = {"kind": "unanswerable"} if kind == "unanswerable" else {
        "kind": kind, "facts": ["20"], "sources": ["vacation_policy.md"], "forbidden": ["confirmed"]}
    if kind == "half":
        case["missing"] = "sick"
    text = "You get 20 days. CONFIRMED" if claims == "confirmed" else "You get 20 days."
    a = run(search, *([Claim(text, VAC, QUOTE)] if claims else []), missing=missing)
    assert (run_answers.judge(case, a) == []) is ok


def test_an_interrupted_run_is_continued_and_a_bad_answer_stays_bad(tmp_path, monkeypatch, search):
    monkeypatch.setattr(run_answers, "HERE", tmp_path / "eval")
    monkeypatch.setattr(run_answers, "QUESTIONS", run_answers.QUESTIONS[:4])
    monkeypatch.setattr(run_answers, "retriever", lambda chunks: (search, "test"))
    monkeypatch.setattr(run_answers, "load_corpus", lambda path: [])
    (tmp_path / "eval").mkdir()

    class Flaky:
        model, calls = "fake", 0

        def draft(self, question, chunks):
            Flaky.calls += 1
            if Flaky.calls == 2:
                raise ValueError("the model returned no readable answer")
            if Flaky.calls == 4:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return Draft([])

    monkeypatch.setattr(run_answers, "GeminiEngine", Flaky)
    path = tmp_path / "eval" / "results" / "answers_fake.json"
    run_answers.main(["--sleep", "0"])
    assert len(json.loads(path.read_text())["questions"]) == 3
    run_answers.main(["--sleep", "0", "--resume"])
    questions = json.loads(path.read_text())["questions"]
    assert len(questions) == 4 and Flaky.calls == 5
    assert "no readable answer" in questions[1]["problems"][0]
