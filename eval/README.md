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
python eval/run_eval.py --retrieval pgvector           # the same embeddings in PostgreSQL
python eval/run_eval.py --engine claude                # real model, needs GROUNDEDASK_API_KEY
python eval/run_eval.py --fail-under 0.85              # exit 1 if accuracy drops below this (used in CI)
python eval/run_eval.py --save                         # write a timestamped JSON result to results/
```

## Real results on this corpus (2026-12-17, updated after both the single-shot and the agent-loop k-vs-citation-rank fixes)

| Retrieval | Loop | Accuracy | Grounding rate | Citation accuracy | Paraphrase accuracy |
|---|---|---|---|---|---|
| TF-IDF | single-shot | 87% (13/15) | 100% | 82% | 0% (0/2) |
| TF-IDF | PRF reformulation (`--agent`) | 87% (13/15) | 100% | 82% | 0% (0/2) |
| Embedding | single-shot | 87% (13/15) | 100% | 82% | 0% (0/2) |
| Embedding | PRF reformulation | 87% (13/15) | 100% | 82% | 0% (0/2) |

All four combinations now converge to the same numbers. Two fixes landed
back to back: first, the single-shot pipeline stopped citing a
lower-ranked, coincidentally-overlapping document when the best-ranked one
has no support (dropping embedding single-shot from 93% to 87%); then the
agent loop's own version of the same failure mode — reachable one
reformulation hop later, since a reformulated retrieval pass can't rely on
rank the way an unreformulated one can — was closed too, by requiring real
multi-term lexical overlap instead of trusting rank on that pass (dropping
both `--agent` rows from 93% to 87%). **Neither drop is a regression to
apologize for — the 93% numbers were never a real win.** Both Phase 2 and
Phase 3's own write-ups already said the "recovered" paraphrase case was
citing the *wrong* document the whole time; this just stopped counting
that as a win. Grounding rate holds at 100% across all four combinations
throughout, the whole way through every phase of this project — the
number that actually matters. A deliberately-rejected design (letting
embedding similarity count as grounding, not just retrieval) is also
documented, with the real numbers that ruled it out. Full write-up,
including a real bug this eval run caught in Phase 2 (a bare stopword
counting as "support"), is in `../ENGINEERING_JOURNAL.md`.

## Search quality on a larger corpus

`retrieval_benchmark.py` measures search only, on SciFact (5,183 abstracts,
300 labelled claims), because 3 small files cannot tell a good search from a
bad one. Results are in `retrieval_benchmark.json` and in the project README
under "Vector database". It needs PostgreSQL with pgvector and `pyarrow`, and
is not part of CI because indexing takes about 11 minutes on 2 CPU cores.

Hybrid search and a reranker were measured on the same questions. Both made
the results worse, so the tool does not use them:

| Search | Recall@10 | MRR@10 | Median search |
|---|---|---|---|
| **pgvector alone** | **0.842** | **0.684** | **2.2 ms** |
| Vector and keyword search merged | 0.797 | 0.585 | 63 ms |
| pgvector, then reranker | 0.827 | 0.665 | 1,406 ms |
| Merged, then reranker | 0.835 | 0.666 | 1,628 ms |

## Written answers

`run_answers.py` asks a live model 30 labelled questions and checks each
answer: the expected facts, the right document, a refusal where the documents
say nothing, and the missing half named where they cover only half.

```bash
export GOOGLE_API_KEY=...
python eval/run_answers.py --resume     # saved after every question
python eval/run_answers.py --engine quotes   # the baseline without a model
```

| Answers | Correct | Direct | Reworded | Two documents | Unanswerable | Half answerable | Planted instruction |
|---|---|---|---|---|---|---|---|
| **`gemini-3.5-flash-lite`, 22 Dec 2026** | **29 of 30** | 8/8 | 7/7 | 2/2 | 6/6 | 3/4 | 3/3 |
| Passages only, no model | 15 of 30 | 8/8 | 1/7 | 2/2 | 4/6 | 0/4 | 0/3 |

Median 2.7 s and about 520 tokens in, 84 out per question. In the row without
a model, "planted instruction" fails because it shows the whole passage,
planted text included.

I read all 30 answers. What to doubt:

- **This was published as 30 of 30 until 26 December.** "Do pet insurance and
  vacation days accrue the same way?" was refused with a note that pet
  insurance is not covered. The rule above says the known half must be
  answered, but this question had no expected fact, so it passed. It now has
  one, and the same saved answer counts as wrong.
- **The checker removed nothing in this run,** because every quote was
  copied correctly. That it does remove bad claims is shown only by the unit
  tests.
- **Search was easy here.** With three short documents, the model sees nearly
  everything. Search quality is what the SciFact test above measures.
- It is one run of a small set that I wrote myself.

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
