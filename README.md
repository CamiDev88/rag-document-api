# RAG Document API

[![CI](https://github.com/CamiDev88/rag-document-api/actions/workflows/ci.yml/badge.svg)](https://github.com/CamiDev88/rag-document-api/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A citation-backed Retrieval-Augmented Generation (RAG) API. Upload PDF documents, ask questions in plain language, and get answers grounded in your own files — every answer points back to the exact document and page it came from.

Built as a reference implementation of a **hexagonal architecture** in Python: the same use cases are exposed over both a REST API and an MCP server, the LLM/embedding backend is swapped with an environment variable (cloud provider or a fully local Ollama model), and the whole stack runs with `docker compose up` at zero cost.

## Features

- **Upload → ask, with citations.** Every answer lists the source document, page, and excerpt it was grounded in.
- **Semantic search** over your own documents, independent of the Q&A flow.
- **Follow-up questions that work, with no server-side conversations.** Send the preceding turns and "and when does that expire?" is rewritten into a self-contained question before retrieval — see [Follow-up questions](#follow-up-questions).
- **Two inbound adapters, one set of use cases.** A REST API and an [MCP server](#mcp-server) (e.g. for Claude Desktop) expose the exact same application logic.
- **Multi-workspace isolation, held by the schema.** Every operation is scoped by `workspace_id`, and a chunk's workspace is half of a composite foreign key into its document — so text filed under a workspace that is not its document's cannot be inserted at all, bug or no bug.
- **Model-agnostic.** Chat and embedding models are plain [LiteLLM](https://docs.litellm.ai/) model strings — point them at OpenAI, Anthropic, or a local [Ollama](https://ollama.com/) model without touching code.
- **Async ingestion.** Upload returns immediately; extraction/chunking/embedding happens in the background, with the document moving through `pending → ready` / `failed`.
- **Contract-first API.** The OpenAPI spec is exported to a versioned `openapi.json`; CI fails the build if the code and the committed contract ever disagree.
- **No real AI calls in CI.** Every port (LLM, embeddings, vector store, document repository) has a fake adapter, so the full test suite runs in seconds with zero API keys.
- **Published as a container image.** Every push to `main` pushes it to GHCR, for running this service without a clone — see [Container image](#container-image).

## Architecture

Hexagonal / ports-and-adapters: the domain and use cases have no idea whether they're being called from an HTTP request or an MCP tool call, and no idea whether "the LLM" is OpenAI, Claude, or a local Llama model.

```mermaid
flowchart LR
    subgraph inbound["Inbound adapters"]
        REST["REST API<br/>(FastAPI)"]
        MCP["MCP server<br/>(stdio)"]
    end

    subgraph application["Application"]
        UC["Use cases<br/>Upload · Ingest · Search · Ask · List"]
    end

    subgraph domain["Domain"]
        Ports["Ports (interfaces)<br/>LLMProvider · EmbeddingProvider<br/>VectorStore · DocumentRepository<br/>TextExtractor · IngestionQueue"]
    end

    subgraph outbound["Outbound adapters"]
        LiteLLM["LiteLLM<br/>(OpenAI / Anthropic / Ollama)"]
        PgVector["Postgres + pgvector"]
        Pypdf["pypdf"]
        BgTasks["FastAPI BackgroundTasks"]
    end

    REST --> UC
    MCP --> UC
    UC --> Ports
    Ports -.implemented by.-> LiteLLM
    Ports -.implemented by.-> PgVector
    Ports -.implemented by.-> Pypdf
    Ports -.implemented by.-> BgTasks
```

- **`domain/`** — framework-free entities (`Document`, `Chunk`, `Answer`, ...) and the port interfaces above.
- **`application/use_cases/`** — one class per use case (`UploadDocument`, `IngestDocument`, `SearchDocuments`, `AskQuestion`, `ListDocuments`), each depending only on ports.
- **`adapters/inbound/rest/`** — FastAPI routers/schemas that translate HTTP into use case calls.
- **`adapters/inbound/mcp/`** — an MCP server exposing `list_documents`, `search_documents`, `ask_question` as tools, built from the same `Services`/use cases as the REST layer.
- **`adapters/outbound/`** — real implementations (LiteLLM, pgvector, Postgres, pypdf) plus a `fakes/` package used by every automated test.
- **`composition.py`** — the single place that wires which adapter backs each port, based on `Settings`.

## Tech stack

Python 3.12 · FastAPI · [MCP SDK](https://modelcontextprotocol.io/) · PostgreSQL + [pgvector](https://github.com/pgvector/pgvector) · SQLAlchemy 2 (async) · Alembic · [LiteLLM](https://docs.litellm.ai/) · pypdf · pytest · Ruff · mypy (strict) · Docker · GitHub Actions.

## Quickstart

Requires Docker and Docker Compose. No API key needed for this first run — it uses the built-in fake LLM/embedding adapters.

```bash
cp .env.example .env
docker compose up -d --build
curl http://localhost:8000/health
```

That is this service on its own — one compose file, nothing else to pass. To
run it together with the portal that consumes it, see [Running it with the
Knowledge Base Portal](#running-it-with-the-knowledge-base-portal); the
combined stack lives in that repository.

Upload a document and ask a question:

```bash
# The leading @ is required — it tells curl to upload the file's content,
# not the literal path string. Use $HOME rather than ~, which curl's -F
# does not expand even inside quotes.
curl -X POST http://localhost:8000/v1/documents \
  -H "X-Workspace-Id: demo" \
  -F "file=@$HOME/Downloads/your-file.pdf"

curl -X POST http://localhost:8000/v1/questions \
  -H "X-Workspace-Id: demo" -H "Content-Type: application/json" \
  -d '{"question": "What does this document say about refunds?"}'
```

Interactive API docs: http://localhost:8000/docs.

### Follow-up questions

This service stores no conversations, and that is deliberate: it stays
horizontally scalable, and conversation ownership belongs to the consumer that
already knows who the user is and which tenant they are in. It does not mean
follow-up questions cannot work.

Send the preceding turns and the question is resolved against them first:

```bash
curl -X POST http://localhost:8000/v1/questions \
  -H "X-Workspace-Id: demo" -H "Content-Type: application/json" \
  -d '{
        "question": "And when does it expire?",
        "history": [
          {"question": "How much paid leave is there?", "answer": "Twenty days per year."}
        ]
      }'
```

The response carries `resolved_question` — here, something like *"When does
unused paid leave expire?"* — which is the question **retrieval actually ran
on**. It is `null` when no history was sent, and also when the rewrite came
back unusable, which is what the default `fake` provider returns: it echoes its
prompt. This example therefore needs a real model configured to show a rewrite.

Why rewrite at all, rather than just handing the model the transcript?
Retrieval is a similarity search over document text. *"And when does it
expire?"* is not similar to anything in a handbook: embedding it finds
whatever happens to rank first, and the model then answers from the wrong
excerpt — confidently, with citations, which is the worst way to be wrong. The
rewrite is what makes the search find the right page; the transcript is then
also given to the model so the wording of the answer follows the conversation.

That costs one extra model call per follow-up, on a short prompt. A rewrite
that comes back empty or implausibly long is discarded in favour of the
question as asked, so a bad rewrite degrades to single-turn behaviour instead
of retrieving against noise. Only the most recent turns are used, and earlier
answers are truncated: they are context for reading the next question, not
material to answer from.

The MCP server's `ask_question` tool takes the same `history` argument, so an
assistant holding a conversation can pass it along.

### Using a real model

Any cloud provider works (`LLM_MODEL`/`EMBEDDING_MODEL` are plain LiteLLM model strings — see the [provider list](https://docs.litellm.ai/docs/providers)):

```bash
# .env — cloud provider
LLM_PROVIDER=litellm
LLM_MODEL=gpt-4o-mini          # any LiteLLM-supported chat model
LLM_API_KEY=sk-...
EMBEDDING_PROVIDER=litellm
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_API_KEY=sk-...
```

**Free option: [Groq](https://console.groq.com/keys)** for the chat model, paired with local Ollama for embeddings — Groq has no embeddings endpoint, so `EMBEDDING_PROVIDER` can't go through it:

```bash
# .env
LLM_PROVIDER=litellm
LLM_MODEL=groq/openai/gpt-oss-120b   # verified working; Groq's catalog changes —
LLM_API_BASE=                        # confirm with GET /openai/v1/models using your key
LLM_API_KEY=gsk_...
EMBEDDING_PROVIDER=litellm
EMBEDDING_MODEL=ollama/nomic-embed-text
EMBEDDING_API_BASE=http://ollama:11434
EMBEDDING_DIMENSIONS=768
```

```bash
docker compose --profile local-models up -d
docker compose exec ollama ollama pull nomic-embed-text
```

Or run fully local with Ollama (no key, no cloud call at all):

```bash
docker compose --profile local-models up -d
docker compose exec ollama ollama pull llama3
docker compose exec ollama ollama pull nomic-embed-text
```

```bash
# .env
LLM_PROVIDER=litellm
LLM_MODEL=ollama/llama3
LLM_API_BASE=http://ollama:11434
EMBEDDING_PROVIDER=litellm
EMBEDDING_MODEL=ollama/nomic-embed-text
EMBEDDING_API_BASE=http://ollama:11434
EMBEDDING_DIMENSIONS=768        # nomic-embed-text's dimension, not 1536
```

> Changing the embedding model's dimension after documents have been ingested requires a new migration and re-ingesting everything — the vector column is fixed-width.

## MCP server

The same use cases are also available as MCP tools — `list_documents`, `search_documents`, `ask_question` — for any MCP-compatible client (e.g. Claude Desktop). All three are annotated as read-only, non-destructive and idempotent, with a closed world: an assistant can call them without asking its user to confirm, and can safely retry one that timed out. Writing — uploading and deleting documents — is deliberately REST-only.

The server talks to Postgres directly, so run it from an environment with `DATABASE_URL` set (`docker compose up -d db` is enough) and the package installed:

```bash
pip install -e .
```

Point Claude Desktop at it in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "rag-document-api": {
      "command": "/absolute/path/to/.venv/bin/rag-document-api-mcp",
      "env": {
        "DATABASE_URL": "postgresql+asyncpg://rag:rag@localhost:5432/rag"
      }
    }
  }
}
```

To try it without any MCP client, the [MCP Inspector](https://modelcontextprotocol.io/docs/tools/inspector) talks to it over stdio with no extra setup:

```bash
npx @modelcontextprotocol/inspector rag-document-api-mcp
```

## Running it with the Knowledge Base Portal

This service answers questions about documents; it has no idea who is asking.
Accounts, tenants, roles, quotas and conversations belong to its consumer — the
[Knowledge Base Portal](https://github.com/CamiDev88/knowledge-base-portal), a
multi-tenant Laravel application that reaches this API through a single gateway
whose PHP DTOs are generated from the `openapi.json` in this repository.

```mermaid
flowchart LR
    Portal["Knowledge Base Portal<br/>accounts · tenants · quotas<br/>conversations"]
    Assistant["MCP client<br/>e.g. Claude Desktop"]

    subgraph service["RAG Document API"]
        Rest["REST adapter<br/>:8000"]
        Mcp["MCP adapter<br/>stdio"]
        UseCases["Use cases"]
        Store[("PostgreSQL<br/>+ pgvector")]
    end

    Models["Chat + embedding models<br/>any LiteLLM provider"]
    Contract[/"openapi.json"/]

    Portal -->|"HTTP · X-API-Key · X-Workspace-Id"| Rest
    Assistant -->|tool calls| Mcp
    Rest --> UseCases
    Mcp --> UseCases
    UseCases --> Store
    UseCases --> Models
    Rest -.exported to.-> Contract
    Contract -.generates the portal's DTOs.-> Portal
```

That portal's compose project brings this service up alongside it, building it
from a clone sitting next to its own. Both repositories, one command, nothing
installed on the host:

```bash
git clone https://github.com/CamiDev88/rag-document-api
git clone https://github.com/CamiDev88/knowledge-base-portal
cd knowledge-base-portal
cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.stack.yml up -d --build
```

Both services, two databases and a WebSocket server, with no API key anywhere —
the models default to the fake adapters, so the whole flow runs and the answers
are stand-ins.

That stack deliberately builds this service rather than pulling the image
below: a registry between a clone and a working system means waiting for a push
to land, a package to be made public, and a local tag to not be silently stale.
The published image is for *running* this service, not for assembling the demo.

Two consequences of splitting it this way are worth naming, because they are
the reason for the split:

- **This service stays stateless.** [Follow-up questions](#follow-up-questions)
  work by the consumer sending the preceding turns, so no request here depends
  on a session living in this process.
- **The contract is checked at both ends.** `openapi.json` is exported from the
  code here and this repository's CI fails if the two disagree; the portal
  generates its DTOs from that same file and *its* CI fails if those drift. A
  schema change surfaces as a build failure in both repositories instead of a
  parsing bug in production.

## Container image

Every push to `main` builds this service and pushes it to the GitHub Container
Registry, under two tags — `:latest` and the commit's SHA, so a specific build
can always be named:

```bash
docker run -p 8000:8000 \
  -e DATABASE_URL=postgresql+asyncpg://user:password@your-postgres:5432/rag \
  ghcr.io/camidev88/rag-document-api:latest
```

It needs a reachable PostgreSQL with the pgvector extension and migrates its
own schema on start. That is for *running* this service somewhere without a
clone. Nothing in either
repository depends on it: both the compose file here and the portal's combined
stack build from source, so a fresh clone needs no registry and no account.

Three things worth knowing about it:

- **It is built for `linux/amd64` only**, because that is what the GitHub
  runner is. On Apple Silicon the pull above fails outright — `no matching
  manifest for linux/arm64/v8` — rather than falling back, so add
  `--platform linux/amd64` and it runs under emulation. Publishing a
  multi-architecture image is one line in the workflow; it is not done here
  because the arm64 half would be built under QEMU on every push to `main`,
  and nothing in either repository pulls this image in the first place — both
  compose paths build from source.
- **A new package is private, even on a public repository.** Until its
  visibility is changed — in this repository's **Packages** panel, under the
  package's own settings — anyone pulling it gets `denied`. The repository being
  public does not change that.
- **The publish step runs only after the tests, the type check and the contract
  check pass**, and only on `main`. A pull request never publishes.

## Configuration

All configuration is environment variables (see `.env.example`); nothing is ever hardcoded or committed.

| Variable | Purpose |
|---|---|
| `API_KEY` | Required in the `X-API-Key` header by every caller. Empty disables auth (local dev only). |
| `DATABASE_URL` | Async SQLAlchemy connection string. |
| `LLM_PROVIDER` / `EMBEDDING_PROVIDER` | `fake` (default, no key, no network) or `litellm`. |
| `LLM_MODEL` / `EMBEDDING_MODEL` | Any [LiteLLM model string](https://docs.litellm.ai/docs/providers) — cloud or `ollama/...`. |
| `LLM_API_BASE` / `EMBEDDING_API_BASE` | Override the provider's base URL (e.g. the Ollama container). |
| `LLM_API_KEY` / `EMBEDDING_API_KEY` | Your own key for the chosen cloud provider. Never committed. |
| `EMBEDDING_DIMENSIONS` | Must match the embedding model; sizes the `vector` column. |
| `DEFAULT_TOP_K` | Default number of chunks retrieved per search/question. |

## Testing

Nothing needs to be installed on your machine. The toolbox image carries the
dev dependencies:

```bash
docker compose run --rm --build tools                         # lint + types + contract + tests
docker compose run --rm --build tools pytest -q tests/unit    # just the fast ones
```

**Keep the `--build`.** That image holds a copy of the source, so without it
Compose reuses whatever it built last — checking outdated code while still
reporting success.

The integration tests run against `db_test`, a throwaway Postgres on tmpfs that
is migrated on every run. They deliberately do **not** use the database the
`api` service owns: a check must not write into real data, and a running
installation's schema is built for whatever `EMBEDDING_DIMENSIONS` it uses,
which need not match the default the tests assume.

With Python installed locally, the `make` targets run the same gates.

No test anywhere calls a real model: every LLM/embedding call in the test suite goes through an in-memory fake. Real-model testing is a local, manual step — export your own key and point `LLM_PROVIDER=litellm` at it.

## API contract

`openapi.json` is generated from the FastAPI app, never hand-written:

```bash
# Regenerate it after changing a route or a schema
docker compose run --rm -v "$PWD":/app tools python scripts/export_openapi.py

# Fail if the committed file and the code disagree (also part of `tools`)
docker compose run --rm --build tools python scripts/export_openapi.py --check
```

The contract states the limits too: a question or a search query is at most
2,000 characters, a conversation at most 20 turns, and only the most recent six
reach the model. Declaring them in the schema is what makes an oversized
request fail here, with a 422 naming the field, instead of being refused by the
model provider after the tokens have already been spent.

The check runs on every CI build, so the contract in the repo can never silently drift from what the code serves.

Dependencies are pinned to exact versions in `pyproject.toml` because of this
check and the formatting one: both compare generated output against a file
committed next to the code, and that output belongs to a library version
rather than to this repository. With open ranges the same commit passes today
and fails next month on a clone nobody has touched — which is precisely what
happened when FastAPI began emitting `"format": "binary"` for an upload field.
Raising a pin is a deliberate step: bump it, run `make check`, and regenerate
whatever it reports as drifted. That matters beyond tidiness: the [Knowledge Base Portal](https://github.com/CamiDev88/knowledge-base-portal) **generates its PHP DTOs from this file**, and its own CI fails if they drift from it. A schema change here therefore surfaces as a build failure there, rather than as a parsing bug in production.

The `-v "$PWD":/app` is what writes the result into your working tree; without it the container regenerates the copy inside its own image and throws it away.

## Project structure

```
src/rag_api/
├── domain/              entities + ports (no framework imports)
├── application/         use cases (one class each)
├── adapters/
│   ├── inbound/rest/    FastAPI app, routers, schemas, auth
│   ├── inbound/mcp/     MCP server (list_documents, search_documents, ask_question)
│   └── outbound/        LiteLLM, pgvector, Postgres, pypdf, fakes/
├── ingestion/           chunking (pure functions)
└── composition.py       wires ports to adapters from Settings
```

## Roadmap

- [x] Combined compose stack with the [Knowledge Base Portal](https://github.com/CamiDev88/knowledge-base-portal), building both services from source
- [ ] A callback on ingestion completion, so a consumer does not have to poll for status
- [ ] Hybrid retrieval (keyword alongside vector), for questions that turn on an exact term

## License

[MIT](LICENSE)
