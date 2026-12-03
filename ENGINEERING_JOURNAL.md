# Engineering journal

Real bugs found while actually running the adversarial suite, not assumed
to pass. Written up as they happened, per the toolkit's own honesty rule.

## Bug 1 — the "safe" engine answered a question with zero real support

**Found by:** `test_scenario1_safe_refuses_ungrounded_question`, first run.

**Symptom:** asking "What is the company's policy on pet insurance
reimbursement?" (something the fixture documents never mention) got a
confident answer citing `vacation_policy.md#0`, not the required
`NOT FOUND IN THE DOCUMENTS` refusal.

**Root cause:** `SafeAnswerEngine`'s support check counted any shared word
longer than 3 characters as "meaningful overlap." The word **"policy"**
appears in the question and in the Vacation Policy document's own heading —
a coincidental generic-word match, not real evidence the document answers
the question.

**Fix:** added a `_GENERIC_TERMS` exclusion list (`policy`, `company`,
`employee`, `document`, `work`, `days`, etc.) so a shared word only counts
as support if it is not on that list.

**Regression test:** `test_scenario1_safe_refuses_ungrounded_question`
(already existed; it's what caught the bug — kept as the permanent
regression guard).

## Bug 2 — the grounding checker couldn't actually catch the broken engine on this exact case

**Found by:** `test_scenario1_broken_hallucinates_instead_of_refusing`,
after fixing Bug 1.

**Symptom:** the deliberately-broken engine was *supposed* to fail this
test (it never refuses, even with no support) — and it did fail
`result.refused is False`, as expected — but the specific `report.problems`
message the test checked for ("nothing being retrieved") never appeared,
because the retriever's weak TF-IDF match on "policy" meant something
*was* technically retrieved. The checker had no independent way to say
"retrieved, but doesn't actually support this question."

**Root cause:** `check_grounding()` only validated that cited chunk IDs
were real (not hallucinated) and that citations existed when something was
retrieved. It never independently re-derived whether a citation's content
actually, lexically supports the specific question asked — it trusted that
judgment to live inside `SafeAnswerEngine` alone, which meant a different
(broken) engine could never be caught by the same rule.

**Why this matters more than it looks:** a verifier that only checks "is
the citation real" and not "does the citation actually support this"
is exactly the kind of check that looks like grounding but isn't — the
same class of gap ClearScan's own `letter_checks.py` README admits for
claims that use no listed tool/number.

**Fix:** moved the lexical-support check out of `SafeAnswerEngine` and into
`check_grounding()` itself, as an independent re-check against the
question text, applied to *any* engine's output, not just the safe one's
self-report.

**Regression test:**
`test_scenario1_broken_hallucinates_instead_of_refusing`, now passing
specifically because the independent check in `grounding.py` catches it,
not because the broken engine happens to also fail some other way.

## What this proves, and what it doesn't

Both bugs were caught by actually executing the test suite against real
code, the first run, not by reading the code and assuming it was correct —
consistent with the toolkit's "evidence that could actually expose an
error" standard. What this does **not** prove: that this would catch every
real hallucination or every injection phrasing against a real LLM. The
`SafeAnswerEngine` and `BrokenAnswerEngine` are deterministic stand-ins
chosen specifically so the test suite's own discriminating power could be
proven today, with no API key. See `DESIGN.md` and the README's "Known
limitations" section for what validating this against a real model would
require.
