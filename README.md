# Ask Your Docs

[![tests](https://github.com/Victoria-Fedkova/ask-your-docs/actions/workflows/tests.yml/badge.svg)](https://github.com/Victoria-Fedkova/ask-your-docs/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Chat with your PDFs and web pages. Upload a document or paste a URL, ask a question in plain
English, and get a short answer that cites the exact passages (and PDF pages) it came from.

Built with **Python, FastAPI, OpenAI and a vector search index**. Runs locally or in Docker,
works without an API key in an offline mode, and has a public demo mode with per-visitor
sessions and usage limits.

**Live demo:** https://ask-your-docs-i65o.onrender.com (free instance: the first load after a quiet period takes about a minute)

![Screenshot](docs/screenshot.png)

## What it does

- **Upload PDF, TXT or Markdown files**, or **add any web page by URL**. Text is extracted,
  cleaned (menus, scripts and footers are dropped from HTML) and split into overlapping chunks.
- **Semantic search**: chunks are embedded with OpenAI embeddings and ranked by cosine similarity.
- **Grounded answers**: the top passages go to the chat model with instructions to answer only
  from them and cite `[1]`, `[2]`. If nothing relevant is found, it says so instead of guessing.
- **Sources you can check**: every answer returns file name or URL, PDF page number,
  similarity score and an excerpt.
- **Persistent index**: documents survive restarts. Re-uploading a file replaces the old copy.
- **REST API with OpenAPI docs** at `/docs`, plus a small web UI at `/`.
- **Safe to expose publicly**: URL fetching blocks private and local addresses (SSRF protection)
  and connects to the exact address it checked, so DNS rebinding can't slip past it;
  checks every redirect and caps page size; demo mode isolates visitors and limits spend.

## Quick start

```bash
git clone <this-repo> && cd ask-your-docs
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env          # add your OPENAI_API_KEY
uvicorn app.main:create_app --factory --reload
```

Open http://localhost:8000. Without `OPENAI_API_KEY` the app still runs: it uses a local
keyword-hashing embedder and returns the best matching passage instead of a generated answer.

### Docker

```bash
docker build -t ask-your-docs .
docker run -p 8000:8000 --env-file .env -v ayd-data:/data ask-your-docs
```

### Deploy on Render (free)

The repo includes `render.yaml`. In Render choose **New → Blueprint**, pick this repository and
paste your `OPENAI_API_KEY` when asked. It deploys the Docker image with `DEMO_MODE=true`.

### Public demo mode

With `DEMO_MODE=true` every browser gets its own temporary, in-memory index (kept for an hour)
with a sample handbook preloaded, so visitors can ask questions right away and never see each
other's files. Usage is capped per session and IP, with a global daily cap, so a public link
can't run up the OpenAI bill:

| Variable | Default |
|---|---|
| `DEMO_MAX_DOCUMENTS` | `3` |
| `DEMO_MAX_UPLOAD_MB` | `5` |
| `DEMO_QUESTIONS_PER_HOUR` | `20` |
| `DEMO_DAILY_QUESTION_CAP` | `300` |
| `DEMO_SESSION_TTL_MINUTES` | `60` |
| `DEMO_MAX_SESSIONS` | `200` (least recently used are dropped) |

| `TRUSTED_PROXY_HOPS` | `0` |

**Client IP behind a proxy.** The per-IP limit only works if the IP can't be faked. The left part
of `X-Forwarded-For` is whatever the client sent, so the app reads the address that many entries
from the right, i.e. the one written by the outermost proxy you control. Use `0` when the app is
reached directly, `1` behind a single nginx, and `3` on Render (set in `render.yaml`).

The session cookie is `SameSite=None; Secure` over HTTPS, so the demo also works embedded in an
`<iframe>` on another site.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/api/documents/upload` | multipart `file` (.pdf, .txt, .md) | `{source, chunks}` |
| `POST` | `/api/documents/url` | `{"url": "https://..."}` | `{source, chunks}` |
| `GET` | `/api/documents` | | list of sources with chunk counts |
| `DELETE` | `/api/documents?source=...` | | `{removed_chunks}` |
| `POST` | `/api/ask` | `{"question": "..."}` | `{answer, sources[]}` |
| `GET` | `/api/health` | | provider and index size |

```bash
curl -F file=@handbook.pdf localhost:8000/api/documents/upload
curl -H 'content-type: application/json' \
     -d '{"question": "How many vacation days do employees get?"}' \
     localhost:8000/api/ask
```

```json
{
  "answer": "Employees get 24 paid vacation days per year [1].",
  "sources": [
    {"n": 1, "source": "handbook.pdf", "page": 2, "score": 0.83, "excerpt": "Vacation policy: ..."}
  ]
}
```

## How it works

```
PDF / URL ──► loaders.py ──► chunking.py ──► llm.embed() ──► store.py (numpy index on disk)
                                                                   │
question ──► llm.embed() ──► top-k cosine search ──────────────────┘
                                    │
                                    ▼
                    llm.answer(question, passages) ──► answer + cited sources
```

| File | Role |
|---|---|
| `app/loaders.py` | PDF (per page), text and HTML extraction |
| `app/chunking.py` | Overlapping chunks that break on paragraphs and sentences |
| `app/llm.py` | `OpenAIProvider` (embeddings + chat) and `OfflineProvider` |
| `app/store.py` | Thread-safe vector store persisted as `chunks.json` + `vectors.npy` |
| `app/rag.py` | Ingest and question-answering pipeline |
| `app/demo.py` | Per-visitor sessions and rate limits for the public demo |
| `app/main.py` | FastAPI routes and the web UI |

The store is intentionally simple and handles thousands of chunks in memory. For larger
collections, replace it with pgvector, Qdrant or Chroma behind the same `add` / `search`
interface. The provider interface makes it easy to switch to another LLM vendor.

## Configuration

All settings come from environment variables or `.env`:

| Variable | Default | |
|---|---|---|
| `OPENAI_API_KEY` | none | Enables OpenAI; offline mode without it |
| `CHAT_MODEL` | `gpt-4o-mini` | Model that writes answers |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model for vectors |
| `DATA_DIR` | `./data` | Where the index is saved |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `150` | Characters per chunk / shared between chunks |
| `TOP_K` | `4` | Passages sent to the model |

## Tests

```bash
pip install -e ".[dev]"
pytest            # 37 tests, no network or API key needed
ruff check . && ruff format --check .
mypy              # strict mode
```

The tests cover chunking, PDF/HTML loading (with a mocked HTTP transport), SSRF protection
(including address pinning against DNS rebinding), retrieval, crash-safe persistence, demo
sessions and rate limits, client IP handling behind proxies, the OpenAI provider (with a fake
client) and the API end to end. CI runs lint, strict type checks and tests on Python 3.11–3.13.

## License

MIT
