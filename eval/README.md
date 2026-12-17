# Eval harness

`run_eval.py` runs a labeled set of 15 questions (`dataset.jsonl`) against
the real `fixtures/docs/` corpus and scores: outcome correctness (did it
answer/refuse as expected), citation correctness (when a case names the
source document(s) that must be cited), fabrication checks (text that must
never appear in the answer), and the independent grounding check, broken
down by a `difficulty` tag (`literal`, `cross_document`,
`injection_resistance`, `ungrounded`, `partial_support_trap`,
`paraphrase`).

This is different from `tests/test_adversarial.py`: that suite proves five
*specific* hand-picked failure modes are caught, each with a "broken"
baseline confirmed to actually fail it. This measures an aggregate,
trackable number across a broader labeled set — closer to what "evaluation"
usually means for an LLM application, and the thing that was missing
before this was added (see the project README's former "still open" list).

## Running it

```bash
python eval/run_eval.py                              # TF-IDF, single-shot, safe engine
python eval/run_eval.py --agent                       # TF-IDF + the PRF reformulation loop (agent.py)
python eval/run_eval.py --retrieval embedding          # real embeddings (fastembed), single-shot
python eval/run_eval.py --retrieval embedding --agent  # embeddings + the reformulation loop
python eval/run_eval.py --engine claude                # real model, needs GROUNDEDASK_API_KEY
python eval/run_eval.py --fail-under 0.85              # exit 1 if accuracy drops below this (used in CI)
python eval/run_eval.py --save                         # write a timestamped JSON result to results/
```

## Real results on this corpus (2026-12-17)

| Retrieval | Loop | Accuracy | Grounding rate | Citation accuracy | Paraphrase accuracy |
|---|---|---|---|---|---|
| TF-IDF | single-shot | 87% (13/15) | 100% | 82% | 0% (0/2) |
| TF-IDF | PRF reformulation (`--agent`) | 93% (14/15) | 100% | 82% | 50% (1/2) |
| Embedding | single-shot | 93% (14/15) | 100% | 82% | 50% (1/2) |
| Embedding | PRF reformulation | 93% (14/15) | 100% | 82% | 50% (1/2) |

Two genuinely different mechanisms (query reformulation vs. real dense
retrieval) land on the same accuracy number here, for different reasons —
and combining them adds nothing further on this eval set. Grounding rate
holds at 100% across all four combinations: more retrieval power, by two
different routes, without ever trading away the refuse-rather-than-guess
guarantee. Neither fully solves paraphrase: one case still correctly
refuses (no lexical overlap even after finding the right document), and
the other still cites the *wrong* document at the default k despite
embeddings ranking the right one first — both named honestly, not
smoothed into a clean "93%" headline. A deliberately-rejected design
(letting embedding similarity count as grounding, not just retrieval) is
also documented, with the real numbers that ruled it out. Full write-up,
including a real bug this eval run caught in Phase 2 (a bare stopword
counting as "support"), is in `../ENGINEERING_JOURNAL.md`.

## What this doesn't prove

- These are 15 cases over a 3-document, ~1.5KB fixture corpus. The absolute
  percentages mean little outside that context; what's informative is the
  *shape* (uniform 100% except paraphrase, and the measured before/after
  delta), not the raw numbers as a general claim about the system.
- `--engine safe` only. Running `--engine claude` against a real model, with
  a real key, is still the single most important next step named in the
  main README — not done here either.
- No regression tracking over time yet (no CI history of this number across
  commits beyond what `--save`'s JSON files accumulate going forward).
