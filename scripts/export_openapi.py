"""Exports the FastAPI app's live OpenAPI schema to the versioned openapi.json.

Run this after any change to routes or schemas:

    docker compose run --rm --build tools python scripts/export_openapi.py

The committed contract is not decoration: the Knowledge Base Portal generates
its PHP DTOs from it. A route or schema change that nobody exported here would
leave that consumer parsing a shape this service no longer sends, so `--check`
fails the build when the two have drifted — in CI and in the toolbox run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_api.adapters.inbound.rest.app import create_app

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "openapi.json"


def render() -> str:
    return json.dumps(create_app().openapi(), indent=2, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if openapi.json differs from what the code serves, without writing it.",
    )
    arguments = parser.parse_args()

    schema = render()

    if not arguments.check:
        OUTPUT_PATH.write_text(schema)
        print(f"Wrote {OUTPUT_PATH}")
        return 0

    committed = OUTPUT_PATH.read_text() if OUTPUT_PATH.exists() else ""

    if committed == schema:
        print("openapi.json matches the served schema.")
        return 0

    print(
        f"{OUTPUT_PATH.name} is out of date with the routes and schemas in this code.\n"
        "Regenerate it, and regenerate the portal's DTOs from the result:\n"
        "  docker compose run --rm --build tools python scripts/export_openapi.py",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
