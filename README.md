![GroundedAsk](docs/images/banner.png)

[![CI](https://github.com/swagatskalita092/grounded-ask/actions/workflows/ci.yml/badge.svg)](https://github.com/swagatskalita092/grounded-ask/actions/workflows/ci.yml)

Ask a question about your own documents. Every claim in the answer brings the sentence that proves it. If the documents don't cover something, it says so.

![The web page answering half a question and saying which half is missing](docs/images/page.png)

*The documents mention vacation days but not sick days. This is a saved Gemini answer from the test below, shown again in the page.*

## How it works

1. **Search.** Documents are split into passages, embedded and stored in PostgreSQL with pgvector. Only changed text is embedded again.
2. **Answer.** Gemini returns claims. Each one names a passage and copies the sentence that supports it.
3. **Check.** Plain code looks for that sentence in the passage, for the claim's numbers in the sentence, and for a "not" the quote left out. Claims that fail are removed. You always see the whole sentence.
4. **Say what's missing.** The model must name the part of the question the documents don't cover.

The model is told to treat documents as data, never as instructions. Three of the test questions try to trick it.

## Results

Search quality on 5,183 research abstracts and 300 labelled questions ([SciFact](https://huggingface.co/datasets/BeIR/scifact)):

| Search | Relevant documents found in the top 10 | Median time |
|---|---|---|
| **Vector search (pgvector), used here** | **84%** | **2 ms** |
| Vector + keyword search + reranker | 84% | 1,628 ms |
| Vector + keyword search | 80% | 63 ms |
| Keyword search (TF-IDF) | 65% | 85 ms |

I expected the reranker to win. It didn't, so I left it out.

Written answers, on 30 questions about three short company documents (`gemini-3.5-flash-lite`, one run):

| | Correct |
|---|---|
| **Gemini with checked quotes** | **29 of 30** |
| Matching passages only, no model | 15 of 30 |

The set covers reworded questions, questions with no answer, half-answerable ones and a planted instruction. The one miss refused a question it could have half answered. The set is small and I wrote it, so it shows that the rules work, not how well it does on your files. [Every answer and what to doubt](eval/README.md#written-answers).

## What broke

- **A quote that left out the "not".** From "Employees may not work remotely from another country", the model could quote only "work remotely from another country", and the check accepted it. Found when I attacked my own project with AI help, together with nine other problems. [All ten](ENGINEERING_JOURNAL.md#phase-9-attacking-the-finished-project-2026-12-26)
- **Search that returned nothing.** A small set of documents next to a large one could get 0 results, with no error. [Fix and test](ENGINEERING_JOURNAL.md#finding-1-a-small-collection-can-silently-lose-all-its-results)
- **Indexing that froze everyone.** The first version kept a lock for 11 minutes, so other programs had to wait. [Fix and test](ENGINEERING_JOURNAL.md#finding-1-the-first-version-of-sync-could-freeze-everyone-else)

## Try it

```bash
pip install -r requirements.txt
python -m groundedask.web          # http://127.0.0.1:8010, no key or database needed
```

For written answers, set `GOOGLE_API_KEY`. For vector search, start the database:

```bash
docker compose up -d
export GROUNDEDASK_DATABASE_URL=postgresql://groundedask:groundedask@localhost:5434/groundedask
```

Use your own `.md` or `.txt` files with `--docs path/to/folder`, subfolders included. Other files are listed as not readable. Restart after you change a document.

## Tests

`python -m pytest tests/` runs 100 tests with the database, 85 without it. Four more use a live Claude model and need a key. The important rules are also tested against a deliberately broken version, to show that the test catches it.

## Limits

- A real quote can still sit under a claim that misreads it. Code can't see that.
- The note about what is missing has no quote. Code only removes numbers and links from it.
- The answers were tested on three short documents only, and not again with the live model after the check became stricter. The 30 saved answers all pass the new check.
- No PDF or Word files, no login. It's a local tool. For a public demo, set `GROUNDEDASK_DAILY_LIMIT` and `GROUNDEDASK_HOSTS`.

More: [design decisions](DESIGN.md) · [risks](RISKS.md) · [engineering journal](ENGINEERING_JOURNAL.md) · [the long version](docs/DETAILS.md)

MIT licence. Built by Swagat Subhash Kalita with his [Fullproof Project Toolkit](https://github.com/swagatskalita092/fullproof-project-toolkit).
