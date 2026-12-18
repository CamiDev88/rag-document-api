.DEFAULT_GOAL := help
.PHONY: help up down logs check test test-unit test-integration lint format typecheck openapi migrate

# Shortcuts for the commands in the README. Everything runs in a container:
# this repository needs nothing on the host but Docker, so these targets work
# on a fresh clone with no Python, no pip and no virtualenv.

COMPOSE := docker compose

# --build is not optional. The image carries a copy of the source, so without
# it Compose reuses the last image it built and checks stale code while still
# reporting success.
TOOLS := $(COMPOSE) run --rm --build tools

# The same, minus the throwaway test database, for checks that never touch it.
TOOLS_ONLY := $(COMPOSE) run --rm --build --no-deps tools

# And the same again with this working tree mounted, for the tools that are
# meant to *write* files. Without the mount they edit the copy inside the
# image and the result is thrown away when the container exits.
TOOLS_RW := $(COMPOSE) run --rm --build --no-deps -v "$(CURDIR)":/app tools

help:
	@echo "up                Start the service on http://localhost:8000"
	@echo "down              Stop it"
	@echo "logs              Follow the API log"
	@echo ""
	@echo "check             Everything CI runs: lint, format, types, contract, tests"
	@echo "test              The whole test suite"
	@echo "test-unit         Only the fast tests, which need no database"
	@echo "test-integration  Only the PostgreSQL-backed tests"
	@echo ""
	@echo "lint              Ruff, read-only"
	@echo "format            Ruff, rewriting this working tree"
	@echo "typecheck         mypy in strict mode"
	@echo "openapi           Regenerate openapi.json from the current code"
	@echo "migrate           Apply migrations to the running service"

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f api

check:
	$(TOOLS)

test:
	$(TOOLS) pytest -q

# No database needed, so no database is started.
test-unit:
	$(TOOLS_ONLY) pytest -q tests/unit

# Against the throwaway database the compose file defines, never the one the
# running service owns: a check must not write into real data.
test-integration:
	$(TOOLS) pytest -q tests/integration

lint:
	$(TOOLS_ONLY) ruff check src tests scripts migrations

format:
	$(TOOLS_RW) ruff format src tests scripts migrations

typecheck:
	$(TOOLS_ONLY) mypy src tests scripts

openapi:
	$(TOOLS_RW) python scripts/export_openapi.py

# For a migration added since the service started. `make up` already migrates
# on boot, and the container runs the copy of the source baked into its image,
# so the rebuild is what makes a newly written migration visible here.
migrate:
	$(COMPOSE) up -d --build api
	$(COMPOSE) exec api alembic upgrade head
