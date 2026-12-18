# syntax=docker/dockerfile:1

# Nothing but Docker is needed to run or check this service: Python, its
# dependencies and every quality tool live in these stages, never on the host.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# ---- Application ------------------------------------------------------------
FROM base AS app

# Dependencies first so they're cached independently of application code.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY alembic.ini ./
COPY migrations ./migrations

EXPOSE 8000

# A single-instance demo can safely migrate on boot; a multi-replica
# deployment should run migrations as a separate release step instead.
CMD ["sh", "-c", "alembic upgrade head && uvicorn rag_api.adapters.inbound.rest.app:app --host 0.0.0.0 --port 8000"]

# ---- Development / CI toolbox ----------------------------------------------
# The same runtime plus the dev extras, so the suite, ruff and mypy all run
# without Python installed locally:
#   docker compose run --rm --build tools
FROM base AS dev

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[dev]"

COPY alembic.ini openapi.json ./
COPY migrations ./migrations
COPY scripts ./scripts
COPY tests ./tests

CMD ["pytest", "-q"]
