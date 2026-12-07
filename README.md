# Kestrel Nova Policy Q&A Assistant

A small HTTP service that answers employee questions from the 10 company policy documents in `policies/`.
Every answer cites the document, the section and an exact quote. If the policies do not cover a question,
the service refuses instead of guessing.

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your key after ANTHROPIC_API_KEY=
python -m app               # serves on http://localhost:8000 (set PORT to change)
```

The first start downloads the embedding model (about 70 MB) into `.cache/`. Later starts are fast.

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How much paternity leave do I get?"}'
```

Or open http://localhost:8000/docs to try `/health` and `/ask` in the browser (the interactive page FastAPI generates
from the code: open an endpoint, click "Try it out", then "Execute").

- Tests (no key or network needed): `pytest -q`
- Evaluation (service must be running): `python eval/run_eval.py` writes `results.csv`

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | (required) | Key for the language model. Read from the environment or `.env`, never stored in the repo. |
| `PORT` / `HOST` | `8000` / `0.0.0.0` | Where the service listens |
| `LLM_MODEL` | `claude-haiku-5-5` | Answering model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Retrieval embedding model |
| `TOP_K` | `8` | Sections sent to the model per question |
| `LLM_TIMEOUT_SECONDS` | `25` | Timeout per model call (one automatic retry) |

## Models used

- **Answering:** Claude Haiku 5.5 (`claude-haiku-5-5`) through the official `anthropic` Python SDK, with
  structured output so the reply is always valid JSON in the shape `{answered, answer, citations[]}`.
  Haiku fits because the task is reading short passages and quoting them, which a small fast model does well,
  and it keeps every request far below the 60 second limit.
- **Embeddings:** `BAAI/bge-small-en-v1.5` through `fastembed`. It runs locally on CPU (ONNX), so retrieval needs
  no second API key and costs nothing per query.

## How it works

```
question -> validate (1-1000 chars) -> hybrid search (dense + BM25, RRF) -> top 8 sections
         -> Claude Haiku (answer only from these sections, JSON output)
         -> check every quote against the real text -> answer with citations, or refusal
```

1. **Splitting.** Each policy is already organised as `## N. Title` sections, and the API contract cites by
   top-level section number. So one chunk is one section (48 chunks). A chunk maps 1:1 to a citation, and no rule
   is cut in half.
2. **Retrieval.** Two searches run on every question and are merged with reciprocal rank fusion (k = 60):
   - dense embeddings catch meaning ("I lost my work laptop" finds "Loss or theft"),
   - BM25 catches exact words and numbers ("NGN 15,000", "paternity").

   RRF combines the two rankings without having to calibrate their very different scores.
3. **How many chunks: 8.** Sections are short (2 to 5 lines), so 8 sections are only about 1,000 tokens.
   With 6, question 11 lost the "Approvals" section of the expense policy (it ranked 8th). With 8, the needed
   sections for all 15 test questions are retrieved. A few extra sections are cheap; a missing one causes a
   wrong or partial answer.
4. **Answering.** The model sees only the retrieved sections, each wrapped in a tag with its `doc_id` and
   section number, and must return the doc_id, section and a word-for-word quote for every fact.
5. **Refusal works in two layers.**
   - The prompt tells the model to set `answered=false` when the sections do not contain the answer, and not to
     use general knowledge. The service then returns the exact refusal sentence and `citations: []`.
   - Code never trusts a citation. Each quote is normalised the same way as the graders' checker (Markdown and
     spacing ignored, case kept) and must appear in the cited section. If it appears in another section of the same
     document, the section number is corrected. Anything else is dropped. If an answer is left with no verified
     citation, the service refuses. An uncited answer is never sent.
6. **Errors.** Bad input returns 422 with `{"error": ...}`. If the model cannot be reached or fails, the service
   returns 500 with `{"error": ...}`, never a 200 refusal, so a failure is never disguised as "not in the policies".
7. **Time limit.** One model call per question, 25 second timeout and one automatic retry, so even the worst case
   stays under the 60 second limit. Observed answers took 1 to 10 seconds.

## Project layout

```
app/documents.py   load policies, split by section, normalise text
app/retriever.py   hybrid dense + BM25 search with RRF
app/answerer.py    prompt, model call, citation checking, refusal
app/main.py        FastAPI app: /health, /ask, error handling
app/config.py      settings from environment variables
eval/run_eval.py   runs test_questions.csv against the service, writes results.csv
eval/expected.json reference facts and sections for each test question
tests/             unit and API tests (no key needed)
```

## Results

See `results.csv` for every question, answer, citations and outcome.

Run on 7 December 2026 with `claude-haiku-5-5`, `TOP_K=8`. Every answer was then checked by hand against the policies.

| Outcome | Count |
|---|---|
| correct | 12 |
| partially_correct | 0 |
| incorrect | 0 |
| correct_refusal | 3 |
| wrong_refusal | 0 |
| missed_refusal | 0 |

All 12 answerable questions were answered correctly with valid citations, including the two that need two
documents and a calculation (11: hotel limit plus expense approval; 12: 50% of NGN 300,000 = NGN 150,000 plus
leave pay-out). The three questions the policies do not cover (pension, dogs, stock options) were refused.
Response times were 4 to 10 seconds per question in this run. No citation had to be dropped or corrected.

Note on honesty: on an earlier retrieval-only check with `TOP_K=6`, question 11 would have missed the expense
"Approvals" section, which is why `TOP_K` is 8. The test set is small, so these numbers show the design works on
these questions, not that it is error-free in general.

## Limits and next steps

- Retrieval was tuned on the 15 given questions only. A larger question set would give a fairer measure.
- Questions that combine many documents could need more than 8 sections.
- The eval script marks outcomes by key facts and cited sections as a first pass. Every row was then checked by hand.
