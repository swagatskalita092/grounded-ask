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
