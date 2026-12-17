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
python eval/run_eval.py                    # single-shot pipeline, safe engine
python eval/run_eval.py --agent             # with the PRF reformulation loop (agent.py)
python eval/run_eval.py --engine claude     # real model, needs GROUNDEDASK_API_KEY
python eval/run_eval.py --fail-under 0.85   # exit 1 if accuracy drops below this (used in CI)
python eval/run_eval.py --save              # write a timestamped JSON result to results/
```

## Real results on this corpus (2026-12-17)

| Mode | Accuracy | Grounding rate | Citation accuracy | Paraphrase accuracy |
|---|---|---|---|---|
| Single-shot pipeline | 87% (13/15) | 100% | 82% | 0% (0/2) |
| With the reformulation loop (`--agent`) | 93% (14/15) | 100% | 82% | 50% (1/2) |

The reformulation loop recovers one of the two paraphrase cases and leaves
every other category unchanged — including grounding rate, the number that
actually matters (it did not trade safety for recall). It does **not**
recover the other paraphrase case, which has zero lexical overlap with its
answer even after query expansion — that's a real, honest limit, not a
cherry-picked result. Full write-up, including a real bug this eval run
caught (a bare stopword counting as "support"), is in
`../ENGINEERING_JOURNAL.md`.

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
