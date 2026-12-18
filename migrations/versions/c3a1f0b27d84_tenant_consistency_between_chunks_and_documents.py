"""keep a chunk's workspace tied to its document's

Revision ID: c3a1f0b27d84
Revises: af27f28415fa
Create Date: 2026-12-01 10:00:00.000000

`chunks.workspace_id` is a denormalised copy of its document's workspace, kept
so similarity search can filter by workspace without joining `documents` on
every query. Until now nothing stopped the copy from disagreeing with the
original: only application code put the right value there, and tenant
isolation is the last thing that should depend on code being careful.

A composite foreign key makes the mismatch unrepresentable. It needs a unique
key on the parent's `(id, workspace_id)` — redundant with the primary key,
which is exactly what makes it cheap — and it subsumes the single-column
foreign key it replaces, so referential integrity on `document_id` is not
weakened.

PostgreSQL validates the existing rows as it adds the constraint, so on an
installation that already holds a mismatched chunk — which nothing prevented
before this — the upgrade fails with a `ForeignKeyViolationError` naming the
offending pair rather than applying half of it. Find them first:

    SELECT c.id, c.workspace_id, d.workspace_id
    FROM chunks c JOIN documents d ON d.id = c.document_id
    WHERE c.workspace_id <> d.workspace_id;

Each one is a chunk a workspace could retrieve out of a document it cannot
open, so the fix is to delete them and re-ingest that document.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c3a1f0b27d84"
down_revision: str | None = "af27f28415fa"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.create_unique_constraint("uq_documents_id_workspace_id", "documents", ["id", "workspace_id"])

    # PostgreSQL named this itself, because the first migration created the
    # constraint without a name. IF EXISTS so that a schema built some other
    # way — where the generated name may differ — still upgrades instead of
    # failing on a constraint this one only means to supersede.
    op.execute("ALTER TABLE chunks DROP CONSTRAINT IF EXISTS chunks_document_id_fkey")

    op.create_foreign_key(
        "fk_chunks_document_workspace",
        "chunks",
        "documents",
        ["document_id", "workspace_id"],
        ["id", "workspace_id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    op.drop_constraint("fk_chunks_document_workspace", "chunks", type_="foreignkey")
    op.create_foreign_key(
        "chunks_document_id_fkey",
        "chunks",
        "documents",
        ["document_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.drop_constraint("uq_documents_id_workspace_id", "documents", type_="unique")
