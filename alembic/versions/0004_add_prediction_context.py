"""Add prediction_context JSON column to chat_messages.

Revision ID: 0004_add_prediction_context
Revises: 0003_add_web_sources_and_trace
Create Date: 2026-12-10 14:35:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_add_prediction_context"
down_revision: str | Sequence[str] | None = "0003_add_web_sources_and_trace"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.add_column(sa.Column("prediction_context", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.drop_column("prediction_context")
