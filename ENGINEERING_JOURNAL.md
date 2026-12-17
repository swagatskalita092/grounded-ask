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

## Phase 2 — a multi-step retrieval loop, an eval harness, and a third real bug

Added after the original build (above). Two gaps were explicitly named as
"still open" in the README and never closed: no aggregate eval beyond a
handful of hand-picked adversarial scenarios, and no multi-step reasoning
anywhere in the pipeline. Both are addressed together here, because the
same real eval run is what exposed the bug below.

### `eval/run_eval.py`: a labeled set, scored, not vibe-checked

15 labeled questions (`eval/dataset.jsonl`) against the real fixture corpus
(not a synthetic stand-in), tagged by difficulty: literal, cross-document,
injection-resistance, ungrounded, a partial-support trap, and two genuine
paraphrases. Scored for outcome correctness, citation correctness, and
grounding-check pass rate, broken down by difficulty tag. This is a
different kind of evidence than `tests/test_adversarial.py`: that suite
proves five *specific* failure modes are caught; this measures an
aggregate, trackable accuracy number across a broader set.

**Real, first-run result, single-shot pipeline:**

```
accuracy:             87%  (13/15)
grounding_rate:       100%
citation_accuracy:    82%
by difficulty:
  literal                n=7  accuracy=100%
  cross_document         n=1  accuracy=100%
  injection_resistance   n=1  accuracy=100%
  ungrounded             n=3  accuracy=100%
  partial_support_trap   n=1  accuracy=100%
  paraphrase             n=2  accuracy=0%
```

Exactly the gap the README's "known limitations" section already named in
words — TF-IDF retrieval misses real paraphrases — now has a real number
attached to it instead of just an assertion: 0% on the two paraphrase
cases, 100% everywhere else. That's the honest baseline the reformulation
loop below is measured against.

### Bug 3 — a bare stopword counted as "meaningful" support

**Found by:** running `eval/run_eval.py --agent` (not by inspection) while
checking whether the reformulation loop changed any outcomes.

**Symptom:** "Is there a parental leave policy?" — genuinely ungrounded in
this corpus — got a confident, grounding-check-passing wrong answer citing
`suspicious_memo.md#0`, instead of the required refusal.

**Root cause:** the word **"there"** appears, coincidentally, in that
chunk's unrelated closing line ("...no change there"). The `_GENERIC_TERMS`
exclusion list used by both `llm.py`'s engine and `grounding.py`'s
independent checker was a hand-picked list of *this corpus's* business
vocabulary (`policy`, `company`, `employee`, ...) — never a real stopword
list. A genuine function word like "there" is longer than 3 characters and
wasn't on it, so it passed the `len(term) > 3` filter and counted as real
evidence of support. This gap had always existed; the reformulation loop
made it easier to hit in practice, because it retrieves a wider set of
candidate chunks per question than the single-shot pipeline ever
considers, giving an accidental one-word match more chances to be the
chunk that gets checked.

**Fix:** consolidated the two independently-maintained copies of the
generic-term list into one shared definition (`groundedask/support.py`),
and added a real stopword set (`there`, `here`, `also`, `into`, `onto`,
...) alongside the existing domain-specific list. Both `llm.py` and
`grounding.py` now call the same `meaningful_overlap()` function — the
duplication itself (two hand-maintained copies of the same rule) was part
of why this drifted undetected.

**Regression test:**
`tests/test_adversarial.py::test_scenario6_bare_stopword_is_not_mistaken_for_support`.

### The reformulation loop (`agent.py`), measured honestly

**Real result after the Bug 3 fix, same 15-case eval set, loop enabled
(`--agent`, up to 2 reformulations):**

```
accuracy:             93%  (14/15)
grounding_rate:       100%   (unchanged -- the critical number)
citation_accuracy:    82%   (unchanged)
by difficulty:
  paraphrase             n=2  accuracy=50%   (was 0%)
  everything else: unchanged at 100%
```

One paraphrase case (`paraphrase-2`, "Do I need my boss to say yes before I
take time off?") still correctly refuses rather than guessing — PRF
expansion only has distinguishing vocabulary to work with when the
relaxed seed pass retrieves *something*, and here it retrieves nothing at
all (true zero-overlap recall failure — see README's still-open embeddings
item, which this doesn't substitute for).

The other paraphrase case (`paraphrase-1`, "Can I telecommute full time
without needing anyone's sign-off?") flips from refused to answered — but
**cites the wrong document** (`vacation_policy.md`, not
`remote_work_policy.md`, which actually covers remote work approval). The
lexical grounding check still passes, because the words it found really do
overlap *something* in the cited chunk — it is not a hallucinated
citation, just the wrong one for this specific question. This is reported
here precisely because it would be easy to quote "93% vs. 87%" as a clean
win without naming it: raising recall via query expansion can trade away
some precision, and this run is the real, measured evidence of that
trade-off, not a hidden footnote.

The one number that mattered most going in — grounding rate — held at
100% in both modes, which is the actual claim this phase makes: the loop
adds recall without eroding the "never answer without real support"
guarantee (`RISKS.md` invariant 7, `tests/test_agent_loop.py::test_reformulation_does_not_fabricate_support`).

### What this phase proves, and what it doesn't

Proves: a real multi-step retrieve-judge-reformulate-reretrieve-give-up
loop, in production code (not portfolio tooling), that measurably recovers
some but not all paraphrase failures, verified not to weaken the core
safety invariant, with a labeled eval harness quantifying all of it.
Does **not** prove: that PRF query expansion is a substitute for real
semantic (embedding-based) retrieval — `paraphrase-2`'s zero-overlap
failure is exactly the case embeddings would catch and this mechanism
cannot. Still not done: validating any of this against a real Claude API
call (`ClaudeAnswerEngine` remains unexercised) — unchanged from Phase 1.

All 13 tests and both eval runs (single-shot and `--agent`) were re-run
independently on the user's own machine (Python 3.10.12, vs. Python 3.13
in the build environment) and produced identical pass/fail results and
identical accuracy numbers — same cross-verification discipline as the
original build.

## Phase 3 — real embedding-based retrieval, and a design decision that was tried, measured, and rejected

Added to close the gap named at the end of Phase 2: PRF reformulation
recovered one of two paraphrase failures, but `paraphrase-2`'s zero
lexical overlap was explicitly stated as "exactly the case embeddings
would catch." This phase built that, measured it honestly, and found the
real fix is only half of what it looked like going in.

### `groundedask/embeddings.py`: real dense retrieval, verified against the actual gap

`EmbeddingRetriever` uses `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX
runtime, no torch) to embed the corpus once and score queries by cosine
similarity — a genuinely different retrieval mechanism from TF-IDF, not
another lexical trick. Wired in as a second backend (`--retrieval
embedding`), with TF-IDF staying the dependency-free default.

**Real, measured win:** `tests/test_embeddings.py` proves TF-IDF retrieves
*literally nothing* for "Can I telecommute full time without needing
anyone's sign-off?" (zero token overlap with the real answer in
`remote_work_policy.md`), while embedding retrieval at k=1 correctly
ranks that exact document first. That is a true, qualitative capability
TF-IDF does not have at any k or threshold.

### The reason this doesn't fully close the gap: the grounding check is still lexical, on purpose

Finding the right document isn't the same as the engine being willing to
cite it. `SafeAnswerEngine`'s support rule (`support.py`) still requires
real, literal word overlap between the question and the chunk — and a
genuine paraphrase, by definition, often has none. So even with the
*correct* document now ranked first by embeddings, the unchanged lexical
engine still refuses `paraphrase-1` at k=1 (confirmed by
`tests/test_embeddings.py::test_embedding_retrieval_at_k1_still_defers_to_the_lexical_safety_gate`)
— the safer failure mode, not a bug, but also not the clean "paraphrase
now works end to end" result a reader might assume from "added real
embeddings."

**The design decision this forced, tried and measured before being
rejected:** the obvious next step is to let the grounding check accept
embedding similarity as an alternative to lexical overlap. Tested it
directly against this corpus before writing any code to ship it: asked
`"Does pet insurance accrue the same way as vacation days?"` (a question
this project has always correctly refused — `partial-trap-1` in the
eval set) and measured its cosine similarity to its nearest real
document. Result: **0.73** — higher than one of the two genuine
paraphrase questions' similarity to their own correct document (**0.65**
for `paraphrase-1`; a second genuine paraphrase scored 0.82). There is no
single similarity threshold that admits the weaker genuine paraphrase
while rejecting the pet-insurance trap — any threshold permissive enough
to help real paraphrases is also permissive enough to let this wrong
case through. Confirmed in code, not just by inspection:
`tests/test_embeddings.py::test_why_semantic_similarity_was_not_wired_into_the_grounding_check`.

**Decision: did not wire embedding similarity into the grounding check.**
The lexical rule in `support.py` stays the sole gate. This is reported as
a finding, not a failure to finish the work — the alternative, shipped
without this check, would have been a system that answers a
*factually wrong* question with real-looking false confidence, which is
precisely the failure mode this entire project exists to prevent.

### A second real, honest limitation found while verifying this: retrieval rank vs. engine citation

At the default k (4, which happens to be this fixture corpus's entire
size), `paraphrase-1` still gets answered — but citing the *wrong*
document (`vacation_policy.md`, via a coincidental shared word, "full"),
even though embedding retrieval correctly ranks `remote_work_policy.md`
first. The engine scans every retrieved chunk independently for lexical
overlap, without regard to retrieval rank. A narrow k=1 avoids this (the
engine only ever sees the correctly-ranked top document, and correctly
refuses rather than cites the wrong one) but breaks the existing
cross-document test, which needs two real chunks reachable in one
retrieval pass. This interaction is **not fixed** in this phase — fixing
it would mean changing how the engine weighs retrieval rank, which needs
its own adversarial proof before shipping, same discipline as everything
else here. Named honestly in `DESIGN.md` and the README instead of
silently patched.

### Real eval numbers, all four retrieval/loop combinations

| Retrieval | Loop | Accuracy | Paraphrase accuracy | Grounding rate |
|---|---|---|---|---|
| TF-IDF | single-shot | 87% | 0% | 100% |
| TF-IDF | PRF reformulation | 93% | 50% | 100% |
| Embedding | single-shot | 93% | 50% | 100% |
| Embedding | PRF reformulation | 93% | 50% | 100% |

Embedding retrieval alone matches the PRF loop's accuracy — but for a
different reason (better-ranked retrieval vs. a different query
entirely), and combining both adds nothing further on this eval set.
Grounding rate holds at 100% across all four combinations — the actual
claim every phase of this project has been building toward: more
retrieval power, by two completely different mechanisms now, without
ever trading away the refuse-rather-than-guess guarantee.

### What this phase proves, and what it doesn't

Proves: real dense embedding retrieval, genuinely closing a zero-recall
gap TF-IDF cannot reach; and a concrete, measured, adversarially-tested
reason for NOT taking the obvious next step (semantic grounding) that a
less careful version of this project would have shipped. Does **not**
prove: that either paraphrase case is now fully solved end-to-end — one
still correctly refuses rather than fabricate, and the other's "success"
still cites the wrong document at the default k. Both are named, not
hidden. Still not done: the k-vs-citation-rank interaction above, and
(unchanged from Phases 1 and 2) validating any of this against a real
Claude API call.
