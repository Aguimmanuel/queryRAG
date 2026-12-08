# QueryRAG

QueryRAG is a document-grounded question-answering app. Upload a PDF, retrieve relevant passages from that document, and ask questions with page-linked citations. V0 is a small assessment/demo build, not a general-purpose document-understanding system.

> **Demo and evaluation are separate:** *Attention Is All You Need* (AIAYN) is the demonstration document here. The CFPB Electronic Fund Transfers (EFTA) FAQ PDF is used for evaluation only.

## AIAYN demo: five beginner questions (dark-only)

The public QueryRAG service indexed *Attention Is All You Need* as a 15-page PDF with **46 text chunks**. It answered all five beginner-friendly questions with grounded responses and page citations. The uploaded paper was deleted after the capture; the cleanup record shows HTTP 204.

- **Paper:** [Attention Is All You Need (PDF)](demo-assets/aiayn/attention-is-all-you-need.pdf) · [arXiv page](https://arxiv.org/abs/1706.03762)
- **Live app:** [queryrag.onrender.com](https://queryrag.onrender.com/)
- **Full transcript and cited passages:** [demo-transcript-dark5.json](demo-assets/aiayn/demo-transcript-dark5.json)
- **Cleanup confirmation:** [HTTP 204 record](demo-assets/aiayn/cleanup-dark5.txt)


### Video walkthrough

This silent, 32-second screen recording shows the indexed paper, all five questions, the grounded answers, and inline citations in dark mode. If your Markdown viewer cannot play embedded video, [download or open the MP4](demo-assets/aiayn/queryrag-aiayn-demo-dark5.mp4).

<video controls width="100%" poster="demo-assets/aiayn/screenshots-dark5/01-aiayn-indexed-in-library.png">
  <source src="demo-assets/aiayn/queryrag-aiayn-demo-dark5.mp4" type="video/mp4">
  Your browser does not support embedded video.
</video>

### Demo Questions

The **QueryRAG answers** below are the live model output. Each `[1]` is a citation marker in the app. The **plain-language takeaway** is an explanatory paraphrase to make the paper's ideas easier to learn including those outside this field; it is not a second model response.

#### 1. In simple terms, what problem was the Transformer designed to solve?

**QueryRAG answer:** The Transformer was designed to reduce sequential computation (by eschewing recurrence and convolutions entirely) and to draw global dependencies between input and output using entirely an attention mechanism, allowing for significantly more parallelization and faster training times [1].

**Plain-language takeaway:** Older models often process words one after another. The Transformer can work with many word positions at once during training, so the work can run faster. **Paper citation:** [page 2](demo-assets/aiayn/attention-is-all-you-need.pdf#page=2).

#### 2. What does self-attention help a model do?

**QueryRAG answer:** Self-attention helps a model relate different positions of a single sequence in order to compute a representation of the sequence [1].

**Plain-language takeaway:** Each word can use information from the other words in a sentence to help understand its context. **Paper citation:** [page 2](demo-assets/aiayn/attention-is-all-you-need.pdf#page=2).

#### 3. Why does the Transformer add positional encodings?

**QueryRAG answer:** The Transformer adds positional encodings to inject information about the relative or absolute position of the tokens in the sequence, because the model contains no recurrence and no convolution and otherwise would not be able to make use of the sequence order [1].

**Plain-language takeaway:** The model needs a cue about word order—“dog bites person” is different from “person bites dog.” Positional information gives it that cue. **Paper citation:** [page 6](demo-assets/aiayn/attention-is-all-you-need.pdf#page=6).

#### 4. What does using several attention heads let the Transformer do?

**QueryRAG answer:** Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions [1].

**Plain-language takeaway:** Several attention processes can work at once, like spotlights noticing different word relationships. **Paper citation:** [page 5](demo-assets/aiayn/attention-is-all-you-need.pdf#page=5).

#### 5. What task did the paper use to test the Transformer?

**QueryRAG answer:** The paper tested the Transformer on machine translation tasks (specifically the WMT 2014 English-to-German and English-to-French translation tasks) and English constituency parsing [1].

**Plain-language takeaway:** The main demo task was translating between languages; the paper also tested whether the model could identify sentence structure. **Paper citation:** [page 1](demo-assets/aiayn/attention-is-all-you-need.pdf#page=1).

### Screenshots from the demo

**AIAYN is indexed in the Library (15 pages).**

![AIAYN paper indexed in QueryRAG dark mode](demo-assets/aiayn/screenshots-dark5/01-aiayn-indexed-in-library.png)

**A user question, grounded answer, and inline page citation.**

![Transformer question and cited answer in dark mode](demo-assets/aiayn/screenshots-dark5/02-question-1.png)

**The end of the five-question exchange, with citations visible.**

![AIAYN follow-up questions and citations in dark mode](demo-assets/aiayn/screenshots-dark5/06-question-5.png)

## What V0 does

- Accepts PDF uploads and shows indexing progress.
- Extracts page-aware text, splits it into searchable chunks, and stores the document and vectors in PostgreSQL with `pgvector`.
- Uses Gemini embeddings (`gemini-embedding-001`, 768 dimensions) for semantic retrieval and Gemini text generation for grounded answers.
- Shows source citations with filename, page number, and cited passage; citation markers are attached by application code.
- Abstains when retrieved evidence is insufficient.
- Keeps documents scoped to a browser session, allows up to three documents per session, and removes inactive sessions and their documents after 60 minutes by default.
- Supports listing and deleting the session's documents.

### V0 limits and safe use

- **Text-PDF coverage only.** V0 indexes extractable PDF text; scanned/image-only PDFs may not work. It does not embed images or provide image or table understanding. The EFTA results below test questions over extracted PDF text, not image/table comprehension.
- The answer is generated and can still be wrong. Check important claims against the cited passage.
- Questions and extracted passages are sent to the configured Gemini API. Do not upload confidential or sensitive documents to this V0 deployment.
- Session identity is held in page memory, not browser storage. A page refresh starts a new session; inactive session data is cleaned up after the configured idle period.
- Max document size <10mb.

## Stack

- **Frontend:** Next.js, React, and TypeScript; static export for production.
- **API:** FastAPI and Pydantic.
- **Storage/retrieval:** PostgreSQL and `pgvector`.
- **PDF processing:** PyMuPDF4LLM.
- **AI services:** Gemini text generation and embeddings.

## Run locally

### Requirements

- Python 3.12 or newer and [`uv`](https://docs.astral.sh/uv/)
- Node.js 20.9 or newer and npm
- Docker Compose
- A Gemini API key

### 1. Configure the database and environment

From the repository root:

```bash
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`. The example `DATABASE_URL` is configured for the local PostgreSQL service below. Keep `.env` private; it is not a file to commit.

Start PostgreSQL with the required `pgvector` extension:

```bash
docker compose -f local-db/docker-compose.yml up -d
```

### 2. Start the API

In Terminal 1:

```bash
cd backend
uv sync --group dev
uv run --env-file ../.env alembic upgrade head
uv run --env-file ../.env uvicorn queryrag.main:app --reload
```

The API runs at `http://127.0.0.1:8000`. Interactive API documentation is at `http://127.0.0.1:8000/docs`; `/health` checks the process and `/ready` checks database readiness.

### 3. Start the frontend

In Terminal 2, from the repository root:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:3000`. During development, the Next.js server proxies `/api` requests to FastAPI; in production, the static frontend is served by FastAPI from the same origin.

For frontend-specific notes, see [frontend/README.md](frontend/README.md).

## Evaluation

The EFTA evaluation set is `eval/efta_faqs_questions.json`; its source document is `samples/cfpb_efta_faqs.pdf`. It contains 10 questions: seven answerable from the PDF and three intentionally unanswerable. The PDF indexed as **15 pages and 38 text chunks** in each of the two local runs summarized here.

| Local run | Retrieval hit (answerable) | Citation hit (answerable) | Inline citation (answerable) | Expected keyword (answerable) | Answered when answerable | Abstained when unanswerable | Reported median `/api/query` latency | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-768-final-run1` | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | 3/3 | 5,465 ms | 0 |
| `gemini-768-final-run2` | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | 3/3 | 4,684 ms | 0 |

These are two successful local runs against `http://127.0.0.1:8000`, not a production benchmark. The runner defines a retrieval/citation hit as finding at least one expected page; an inline-citation pass means the answer includes a `[n]` marker; keyword matching checks the dataset's expected keyword(s); and answer/abstention behavior is scored from the API's structured insufficient-evidence flag. These automated checks do **not** establish full semantic correctness, so review the per-question answers and citations in the generated reports.

Run the suite against a running local API with a fresh label each time so reports do not overwrite one another:

```bash
uv run --project backend python scripts/run_eval.py \
  --base-url http://127.0.0.1:8000 \
  --label gemini-768-final-run3
```

The runner writes Markdown and JSON reports under `eval/results/`, which also contains older evaluation runs. Commit the reports for the runs you want to preserve alongside any README summary of them. Use a disposable/local database where possible; the runner uploads the EFTA PDF into a fresh session and deletes it at the end.

## API overview

The API contract is documented in [`docs/api/openapi.yaml`](docs/api/openapi.yaml) and interactive docs are available at `/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /api/documents/upload` | Upload and asynchronously index a PDF |
| `GET /api/documents` | List documents in the current session |
| `GET /api/documents/{document_id}` | Read document status and indexing progress |
| `DELETE /api/documents/{document_id}` | Delete a session-owned document |
| `POST /api/search` | Retrieve matching passages and their page provenance |
| `POST /api/query` | Generate a grounded answer with citations or abstain |
| `GET /health` / `GET /ready` | Check API process / database readiness |

## Checks

Backend checks (from `backend/`):

```bash
uv run --group dev ruff check src tests
uv run --group dev ruff format --check . ../scripts
uv run --group dev mypy src tests ../scripts
uv run --group dev pytest -q
```

Database-backed integration tests require `DATABASE_URL`; without it, those tests are skipped.

Frontend checks (from `frontend/`):

```bash
npm run api:types:check
npm test
npm run typecheck
npm run build
```
