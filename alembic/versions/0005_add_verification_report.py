"""Add verification_report JSON column to chat_messages.

Revision ID: 0005_add_verification_report
Revises: 0004_add_prediction_context
Create Date: 2026-12-10 14:45:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_add_verification_report"
down_revision: str | Sequence[str] | None = "0004_add_prediction_context"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.add_column(sa.Column("verification_report", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("chat_messages") as batch_op:
        batch_op.drop_column("verification_report")
