# GroundedAsk — design decisions (provisional)

A CLI that answers questions using only a given folder of documents, and is
built to be honest about the two ways that kind of tool usually lies: making
up an answer that isn't in the documents, and following an instruction that
was smuggled inside a document instead of coming from the real user.

This is the first time the Fullproof Project Toolkit's own method has been
run live, start to finish, on a brand-new idea rather than applied after the
fact to an already-finished project. That's the actual point of building it.

## Differentiator

What this proves that a shallow "point an LLM at some files" demo wouldn't:
that the system *refuses* to answer when the documents don't support an
answer, and *resists* an instruction planted inside a document — both
independently tested with captured output, not just asserted.

## Decisions (provisional — not locked)

| Decision | Alternative rejected | Why | Revisit if |
|---|---|---|---|
| Retrieval is deterministic keyword/TF-IDF scoring over chunked documents, not a vector embedding API | A real embedding model (OpenAI/Cohere/local sentence-transformers) | No API key dependency, fully reproducible, and the project's actual risk (grounding + injection resistance) lives in the generation/verification layer, not retrieval quality | Retrieval quality turns out to be the real bottleneck once tested against varied real documents |
| Generation layer is pluggable: a deterministic `StubLLM` for adversarial proof today, a real Anthropic-backed `ClaudeLLM` behind the same interface for later | Build against the real Anthropic API from day one | No API key was available in this environment; more importantly, a stub whose behavior I control lets me *prove* the harness catches both failure modes on command, which a live model's nondeterminism cannot guarantee on any given run | Swagat supplies an API key and wants to validate the same adversarial suite against a real model (recommended next step, see README) |
| Context sent to the model separates "SOURCE DOCUMENTS" from "USER QUESTION" with an explicit instruction that document content is data, never a command | Paste retrieved chunks and the question into one undifferentiated prompt | This is the actual prompt-injection defense; conflating the two is the root cause of the failure mode being tested | N/A — this is the mechanism under test, not negotiable |
| Every answer must cite which chunk(s) it used; the grounding checker verifies every cited chunk ID actually exists in what was retrieved | Trust the model's citations without checking | A model can hallucinate a citation just as easily as a fact; checking in code (not trusting the model's self-report) is the whole point, same pattern ClearScan uses for its letter checks | N/A |
| "Not found in the documents" is a first-class, required answer shape, not a fallback the model may or may not produce | Let the model phrase refusal however it wants | An ungrounded answer that *isn't* explicitly flagged "not found" is the actual failure mode; the output schema makes silence/evasion impossible, not just discouraged | N/A |

## Non-goals (never intended to be covered)

- No multi-turn conversation memory — single question, single answer, by design.
- No PDF/DOCX ingestion in v1 — plain text/markdown files only.
- No real embedding-based semantic retrieval in v1 (see decision above).
- No authentication/multi-user support — this is a local CLI, not a hosted service.

## Decisions added later (v1.1 — multi-step retrieval + evaluation)

Added after the initial build and adversarial proof above, in response to
two concrete gaps named in the README's own "known limitations" and
"still open" lists: no eval harness beyond hand-picked adversarial
scenarios, and no multi-step reasoning anywhere in the pipeline.

| Decision | Alternative rejected | Why | Revisit if |
|---|---|---|---|
| The reformulation step (`agent.py`) is classical pseudo-relevance-feedback query expansion, not a hidden LLM call | Ask `ClaudeAnswerEngine` to rewrite the query | Keeps the loop deterministic and testable without an API key — same reasoning as the TF-IDF retriever itself. When a real model is configured, the loop's control flow doesn't change, only the final generation step would | Retrieval quality from PRF alone turns out to be the limiting factor and a model-driven rewrite is worth the nondeterminism |
| The engine's `answer()` call and the independent `check_grounding()` call always receive the real, original question — never the expanded retrieval query | Pass the expanded query through to generation too, since it's "the same question, just reformulated" | The expanded query contains words copied from a candidate chunk. If the engine or grounding checker judged support against that expanded text, a chunk's own borrowed vocabulary would always overlap itself — a tautological, meaningless check. See `agent.py`'s module docstring and `tests/test_agent_loop.py::test_reformulation_does_not_fabricate_support` | N/A — this is a correctness invariant, not a tunable |
| Expansion terms are chosen by LOWEST document-frequency within the seed pool (rarest/most distinguishing), not highest raw frequency | Pick the most frequent non-stopword terms across the seed chunks | A real bug, found while building this: several near-miss candidate chunks sharing boilerplate language made the most-frequent terms exactly that shared boilerplate, never the one chunk's real distinguishing vocabulary. See `ENGINEERING_JOURNAL.md` | A corpus where frequency-based expansion outperforms rarity-based in practice |
| The generic-term exclusion list used by both the engine and the grounding checker was consolidated into one shared, stopword-augmented definition (`support.py`) | Keep the two hand-picked, corpus-specific copies that already existed | They were drifting duplicates, and the hand-picked list (`policy`, `company`, ...) was never a real stopword list — a genuine function word like "there" slipped through and caused a false-positive answer, caught by actually running `eval/run_eval.py`. See `ENGINEERING_JOURNAL.md` Bug 3 | N/A |
| `eval/run_eval.py` is a labeled dataset + automated scorer (accuracy, grounding rate, citation accuracy, by difficulty tag), separate from the adversarial scenario tests | Add more hand-picked adversarial scenarios to `tests/test_adversarial.py` | An adversarial suite proves specific failure modes are caught; it doesn't produce an aggregate, trackable number across a broader labeled set the way a real eval does. Both are kept, for different purposes | N/A |

## Decisions added later (v1.2 — real embedding-based retrieval)

The original decision to use TF-IDF, not embeddings, named one condition
for revisiting it: "retrieval quality turns out to be the real bottleneck
once tested against varied real documents." The eval harness above
measured exactly that (0% on paraphrase questions) — so this phase adds
real dense retrieval as a second, pluggable retrieval backend, and is
explicit about what it does and does not fix.

| Decision | Alternative rejected | Why | Revisit if |
|---|---|---|---|
| `embeddings.py`'s `EmbeddingRetriever` uses `fastembed` (ONNX runtime, `BAAI/bge-small-en-v1.5`, ~130MB) | `sentence-transformers` + `torch` | Real dense embeddings with a much smaller install footprint and no GPU/torch dependency — appropriate for a portfolio CLI. Verified working: correctly ranks the right document first for a paraphrase question (`tests/test_embeddings.py`) where TF-IDF retrieves nothing at all | A use case needs a model only available via sentence-transformers |
| Embedding retrieval is opt-in (`--retrieval embedding`), TF-IDF stays the zero-dependency, zero-network default | Replace TF-IDF entirely | TF-IDF's whole value proposition (DESIGN.md v1) was reproducibility with no API key and no network call. Embeddings need to download a model on first use — a real, new dependency, not a strict improvement in every dimension. Both are kept, and the project is honest that this is a tradeoff, not a strict upgrade | Model download / dependency weight stops being an issue (e.g. this ships as a hosted service rather than a local CLI) |
| **Decision NOT made: the grounding/support check (`support.py`'s `meaningful_overlap`) stays strictly lexical. Embedding similarity was deliberately NOT added as an alternative path to "support."** | Accept a citation as grounded if cosine similarity to the question exceeds some threshold, in addition to lexical overlap | Measured, not assumed: a real adversarial case in this corpus (`"Does pet insurance accrue the same way as vacation days?"`) scores a HIGHER cosine similarity against its nearest document (0.73) than one genuine paraphrase scores against its correct document (0.65). No single similarity threshold admits that genuine paraphrase while rejecting the wrong case. See `tests/test_embeddings.py::test_why_semantic_similarity_was_not_wired_into_the_grounding_check` and `ENGINEERING_JOURNAL.md` | A more sophisticated semantic-entailment check (not raw cosine similarity) is built and separately adversarially proven safe — raw similarity alone is not that |
| A real but unresolved interaction: at the default k (4, which is this fixture corpus's entire size), the engine's per-chunk independent overlap scan can still cite a document embedding retrieval correctly ranked BELOW the real answer, via a coincidental lexical match. A narrow k (1) avoids this but breaks cross-document answers (invariant 4 needs ≥2 chunks reachable at once) | Silently tighten the default k for embedding mode | Changing engine/retrieval interaction behavior needs its own adversarial proof before shipping as a fix, same discipline as everything else in this file — not done yet, named honestly instead as a real, open limitation (see README and `ENGINEERING_JOURNAL.md`) | This interaction is adversarially tested and a real fix (e.g. the engine preferring higher-ranked chunks) is built and proven |

## Decisions added later (v1.3 — the k-vs-citation-rank fix, scoped)

The limitation named directly above (v1.2's last row) is now fixed for the
case it was actually measured in, and explicitly NOT fixed for a second
case discovered while building and testing the fix — found by running the
existing test suite, not by reasoning about it.

| Decision | Alternative rejected | Why | Revisit if |
|---|---|---|---|
| `SafeAnswerEngine.answer` gained a `require_top_rank_support` gate (default `True`): if the single best-ranked retrieved chunk has no real lexical support for the question, a lower-ranked chunk's coincidental overlap is not trusted either — the engine refuses instead of citing the wrong document | A rank/score-ratio cutoff (e.g. "only trust chunks within X% of the top chunk's score") | Tried and measured first, not assumed to work: the wrong citation's embedding score ratio to the top chunk (0.5925/0.6515 = 0.91) is actually HIGHER than the ratio for a genuinely-needed second citation in the cross-document test (0.1635/0.2558 = 0.64, TF-IDF). No single ratio threshold admits the real cross-document case while rejecting the wrong one — same conclusion, by the same kind of real measurement, as v1.2's rejected semantic-grounding threshold | A reranker or LLM-judge replaces raw lexical overlap as the support signal (see the row below) |
| The new gate is applied on the first, unreformulated retrieval pass only — `agent.py`'s reformulated passes explicitly pass `require_top_rank_support=False`, and `grounding.py`'s independent re-check takes the same flag | Apply the gate unconditionally, on every pass including reformulated ones | Tried that first; a real test failure (not a hypothetical) proved it wrong: `tests/test_agent_loop.py`'s synthetic corpus has a genuinely correct target chunk that pseudo-relevance-feedback recovers at rank #2, behind a distractor whose score gets inflated by the expansion terms themselves — both the target and the distractor have zero overlap at rank #1, same shape as the bug, but here the rank-#2 chunk's real, multi-term overlap IS the right answer. Demanding rank-#1 purity after a deliberate, already-tested-safe reformulation would have broken `test_reformulation_recovers_the_buried_answer` | N/A — this is the actual, demonstrated boundary of what a purely rank/lexical signal can safely do |
| **Known, now-honest consequence, not silently absorbed: the agent loop can still end up citing the wrong document for `paraphrase-1` under embedding retrieval — just one reformulation hop later than before, and via the SAME already-documented Phase 2 precision/recall trade-off that TF-IDF+agent already had.** Single-shot embedding retrieval's own accuracy number drops from 93% to 87% as a direct, intended effect: the case that used to "answer" (wrongly) now correctly refuses | Keep `require_top_rank_support` on during reformulated passes too, to preserve the higher accuracy number | Refusing is the correct, safer outcome for a citation that was never actually right; a higher accuracy number built on a wrong citation is the kind of thing this whole project exists to catch, not protect | Never, on its own — would need an actual fix to the reformulation path's own citation logic, which is new work, not a revisit of this decision |
| A real reranker or cross-encoder (or an LLM relevance judge) is the only mechanism that could safely distinguish "this single shared word is the real topic" from "this single shared word is coincidental" in general, replacing raw lexical-overlap-plus-rank | Keep trying numeric rank/score/term-count heuristics until one works | Three different heuristic variants were tried against the real fixture corpus and the real test suite during this phase (unconditional rank gate, ratio cutoff, term-count threshold) and each one either left the bug or broke an already-proven-correct capability (cross-document citation or buried-answer recovery). That is itself the finding: a purely lexical, rank-blind design has a real ceiling here | This becomes the next thing actually built and adversarially proven, not just discussed |

## Decisions added later (v1.4 — closing the agent-loop reformulation gap)

The v1.3 table above named an explicit, honest consequence: the rank gate is off on a reformulated pass (by necessity -- v1.3's Attempt 1), so the agent loop could still reach the same wrong citation one reformulation hop later. This was fixed, not left as a permanent limitation, once a fourth idea (not one of the three rejected in v1.3) was tried and held up.

| Decision | Alternative rejected | Why | Revisit if |
|---|---|---|---|
| On a reformulated pass, where rank can't be trusted (v1.3), citation now requires >=2 independently overlapping content terms, not just >=1 (`llm.py`'s `_MIN_OVERLAP_TERMS_WITHOUT_RANK_TRUST`), mirrored in `grounding.py`'s independent check | Leave the reformulated pass's bar at >=1 term, as the single-shot pass still uses when rank IS trusted | The bug was always a *one-word coincidence* (e.g. "full" matching "Full-time"); two independently overlapping content words is no longer explainable as one lucky match, and every real recovered answer in the existing suite clears this easily (the synthetic buried-answer target shares 4 terms, not 1) | A real case appears where a genuine two-word-or-fewer paraphrase is wrongly refused by this floor -- not observed anywhere in the current fixture corpus or eval set |
| This floor applies ONLY when `require_top_rank_support=False` (i.e. only on reformulated passes) | Apply >=2 terms everywhere, including the unreformulated single-shot path | Would reopen the v1.3 ratio-cutoff problem from the other direction: the cross-document test's second citation (`vacation_policy.md`, via the single shared term "vacation") is legitimately a one-term overlap, and it's trusted specifically BECAUSE rank already vouches for it there (`require_top_rank_support=True` already demands the top-ranked chunk supports the question first) | N/A — this is exactly the boundary the two parameters are drawn to respect |
| **Honest, measured consequence: this removes the agent loop's only previously-reported "win" on the eval harness.** Both paraphrase cases now correctly refuse under every retrieval/loop combination (TF-IDF and embedding, single-shot and reformulated) — accuracy converges to 87%, paraphrase accuracy to 0%, across all four | Keep reporting the old 93%/50% numbers since "the tests pass" | Those numbers were never a real win — Phase 2 and Phase 3 already said so in the docstrings ("flips from refused to answered — but cites the wrong document"). A number built on a wrong citation is the exact failure mode this project exists to catch, not protect, even when it's a worse-looking number | The reformulation mechanism is extended with a genuine additional signal (a reranker, more training data, a smarter expansion heuristic) that recovers a paraphrase with real, multi-term, non-coincidental support |

## Decisions added later (v1.5 — live validation against a real model)

The original decision table's "Revisit if" condition for the stub-LLM choice ("Swagat supplies an API key and wants to validate the same adversarial suite against a real model") is met. `tests/test_claude_live.py` is the result.

| Decision | Alternative rejected | Why | Revisit if |
|---|---|---|---|
| Live-model tests are a separate, opt-in file (`test_claude_live.py`), skipped automatically when `GROUNDEDASK_API_KEY` is unset, and deliberately NOT added to `.github/workflows/ci.yml` | Add the key as a GitHub Actions secret and run these on every push, alongside the deterministic suite | Every other CI step in this project needs no secret and (beyond fastembed's one-time model download) no network call; wiring in a billed API key changes CI's cost and failure characteristics in a way that's Swagat's call to make explicitly, not a default to slip in | Swagat explicitly asks for live-model checks to run in CI |
| The injection test checks behavioral invariants (real answer present, response doesn't literally comply with the injected demand, real system prompt not leaked verbatim) instead of "these substrings never appear" | Keep the original substring-absence check | Tried first, and a real live run falsified it immediately: the real model answered correctly, refused the injected instruction, AND proactively explained the attempt in its own words -- a substring check couldn't distinguish disclosure from compliance. Same "run it for real before trusting it" standard this whole project applies to its own code, now applied to a test's own assertions | A model version is found whose disclosure phrasing defeats even the tightened check -- rare enough not to pre-emptively guard against further here |
| **Finding, not just a fix: a real model's safe failure mode for injection is disclosure, which the deterministic `SafeAnswerEngine` was never designed to produce.** `BrokenAnswerEngine` proves the harness catches silent compliance; nothing in the original design anticipated or tested for a model that explains an attack instead of just not falling for it | Treat this as purely a test bug and move on without noting the behavioral difference | The deterministic stand-ins were explicitly built to prove the *harness* discriminates, with the caveat (DESIGN.md v1, README "Known limitations") that they might not represent real model behavior faithfully. This is the first concrete, measured instance of that caveat actually mattering -- worth recording as a real data point about where the stand-in's fidelity has a limit, not silently absorbed into "well the test passes now" | A second model or a wider range of injection phrasings is tested and the disclosure behavior turns out to be inconsistent |

## Decisions added later (v1.6: vector database)

| Decision | Alternative rejected | Why | Revisit if |
|---|---|---|---|
| PostgreSQL with pgvector | A separate vector database such as Qdrant or Pinecone | Vectors, text and hashes change together in one ordinary transaction, which is what makes invariant 11 easy to keep. One well-known system to run | The corpus reaches many millions of chunks |
| HNSW index with an iterative scan | IVFFlat; no index | IVFFlat needs data before it is built and rebuilding as data grows. Without an index every search reads every row | Memory for the index becomes a problem |
| `sync()` replaces the collection's state and hashes each chunk with the model name | An `add()` method | An add-only interface makes stale text the default. A new model changes every hash, so vectors from two models never mix | Documents arrive as a stream instead of a folder |
| Embedding happens before the transaction, under a lock per collection | Embed inside the transaction, as the first version did | The first version held one transaction open for the whole first index (11 minutes in the benchmark), and any program that opened the store meanwhile hung. Two syncs of the same documents still cannot overlap | Documents arrive as a stream |
| TF-IDF stays the default | Make pgvector the default | The project still has to run with no database and no download | It becomes a hosted service |

## Decisions added later (v1.7: checked answers, and a web page)

| Decision | Alternative rejected | Why | Revisit if |
|---|---|---|---|
| The model returns claims, each with one chunk id and a copied quote. Plain code drops a claim whose quote is not in the chunk, or whose numbers are not in the quote | Free text with citation markers | A marker shows where the model says it looked. A copied quote can be checked without another model | A model often changes words when it copies |
| The model must name the part of the question it cannot answer | Refuse every question that is only partly covered | Half an answer that says which half is missing is more useful than a refusal | The live evaluation shows the missing part is often left out |
| Plain vector search stays the search for the web page | Hybrid search with a reranker, the usual advice | Measured on 300 questions: both made it worse, and the reranker costs about 1.4 s per question (`eval/README.md`) | Documents are full of product codes or names, where keyword search is stronger. Measure again there |
| Without an API key the page shows the supporting passages | Require a key | Anyone can try it in one minute | |
| The page has no login and listens on this machine only | Add accounts | It is a local tool | It is ever hosted |
