![GroundedAsk](docs/images/banner.png)

[![CI](https://github.com/swagatskalita092/grounded-ask/actions/workflows/ci.yml/badge.svg)](https://github.com/swagatskalita092/grounded-ask/actions/workflows/ci.yml)

Ask a question about your own documents. Every claim in the answer brings the sentence that proves it. If the documents don't cover something, it says so.

![The web page answering a question from a company policy](docs/images/page.png)

*Running without an API key, so it shows the matching passage. With a Gemini key it writes the answer and quotes the proof.*

## How it works

1. **Search.** Documents are split into passages, embedded and stored in PostgreSQL with pgvector. Only changed text is embedded again.
2. **Answer.** Gemini returns claims. Each one names a passage and copies the sentence that supports it.
3. **Check.** Plain code looks for that sentence in the passage, and for the claim's numbers in the sentence. Claims that fail are removed.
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

## What broke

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

Use your own `.md` or `.txt` files with `--docs path/to/folder`.

## Tests

`python -m pytest tests/` runs 63 tests with the database, 51 without it. Four more use a live Claude model and need a key. The important rules are also tested against a deliberately broken version, to show that the test catches it.

## Limits

- A real quote can still sit under a claim that misreads it. Code can't see that.
- The written answers haven't been scored with a live model yet. [30 questions are ready](eval/README.md#written-answers).
- No PDF or Word files, no login. It's a local tool.

More: [design decisions](DESIGN.md) · [risks](RISKS.md) · [engineering journal](ENGINEERING_JOURNAL.md) · [the long version](docs/DETAILS.md)

MIT licence. Built by Swagat Subhash Kalita with his [Fullproof Project Toolkit](https://github.com/swagatskalita092/fullproof-project-toolkit).
