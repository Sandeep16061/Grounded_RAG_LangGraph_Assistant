"""Add web_sources and node_trace JSON columns to chat_messages.

Revision ID: 0003_add_web_sources_and_trace
Revises: 0002_add_message_response_mode
Create Date: 2026-12-10 14:20:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_add_web_sources_and_trace"
down_revision: str | Sequence[str] | None = "0002_add_message_response_mode"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.add_column(
            sa.Column("web_sources", sa.JSON(), nullable=False, server_default="[]")
        )
        batch_op.add_column(
            sa.Column("node_trace", sa.JSON(), nullable=False, server_default="[]")
        )


def downgrade() -> None:
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.drop_column("node_trace")
        batch_op.drop_column("web_sources")
