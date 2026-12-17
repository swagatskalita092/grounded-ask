"""The single, shared definition of "does this text meaningfully support this
question" -- used by both llm.py's SafeAnswerEngine (to decide whether to cite
a chunk) and grounding.py's independent checker (to re-verify a citation,
without trusting the engine's own judgment).

This used to be two separately hand-maintained copies of the same set and
function, one in each file. A real bug, found by actually running
eval/run_eval.py (not by inspection): "Is there a parental leave policy?" --
a genuinely ungrounded question -- got a confident, "grounded-passing" wrong
answer. Root cause: the word "there" (from an unrelated chunk's incidental
"...no change there" sentence) is not a true stopword, and the old
_GENERIC_TERMS list was a hand-picked list of terms specific to THIS corpus's
vocabulary (policy, employee, document, ...), not a real stopword list, so
ordinary function words like "there", "here", "also", "into" slipped through
the `len(term) > 3` filter and counted as "meaningful" evidence of support.
This had always been a latent gap; the reformulation loop (agent.py) made it
easier to hit in practice, because it retrieves a wider set of candidate
chunks than the single-shot pipeline ever considers for a given question,
giving an accidental one-word match more chances to be the chunk that gets
checked. The fix is here, not in agent.py: the independent verifier should
not have been fooled by this in the first place, regardless of which
component did the retrieving.

Fixed by merging a real stopword list in alongside the corpus-specific
generic-business-term list, and consolidating both call sites to use this
one function. Regression test: tests/test_adversarial.py's
test_scenario_generic_stopword_is_not_mistaken_for_support.
"""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9']+")

# True function words: never evidence of support, regardless of corpus.
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "and", "or", "do", "does", "did", "i",
    "you", "your", "it", "its", "my", "me", "if", "what", "where", "when",
    "how", "who", "can", "will", "about", "this", "that", "these", "those",
    "with", "as", "at", "by", "from", "there", "here", "also", "into",
    "onto", "over", "under", "after", "before", "again", "further", "then",
    "once", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "just", "should", "now", "have", "has", "had", "having",
    "shall", "would", "could", "might", "must", "need", "needs",
}

# Business-generic terms specific to this corpus's domain: not evidence of
# support on their own, because they recur across every unrelated policy
# document in it (a question that only shares "policy"/"document"/"company"
# with a chunk hasn't actually found support for anything specific).
_DOMAIN_GENERIC_TERMS = {
    "policy", "policies", "company", "companys", "employee", "employees",
    "document", "documents", "work", "days", "day", "time", "please",
    "note", "about", "what", "where", "when", "does", "accrue",
}

GENERIC_TERMS = _STOPWORDS | _DOMAIN_GENERIC_TERMS


def meaningful_overlap(question: str, chunk_text: str) -> set[str]:
    """The set of question terms that constitute real, specific lexical
    support in chunk_text -- longer than stray noise, and excluding both
    true stopwords and this corpus's generic business vocabulary."""
    q_terms = set(_WORD_RE.findall(question.lower()))
    c_terms = set(_WORD_RE.findall(chunk_text.lower()))
    overlap = q_terms & c_terms
    return {t for t in overlap if len(t) > 3 and t not in GENERIC_TERMS}
