"""Add user role, full_name, password_hash, and nullable api_key_hash.

Revision ID: 0006_add_user_roles_and_auth
Revises: 0005_add_verification_report
Create Date: 2026-12-10 21:30:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006_add_user_roles_and_auth"
down_revision: str | Sequence[str] | None = "0005_add_verification_report"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.add_column(sa.Column("full_name", sa.String(length=120), nullable=True))
        batch_op.add_column(
            sa.Column(
                "role",
                sa.String(length=16),
                nullable=False,
                server_default="user",
            )
        )
        batch_op.add_column(sa.Column("password_hash", sa.String(length=256), nullable=True))
        batch_op.alter_column(
            "api_key_hash",
            existing_type=sa.String(length=64),
            nullable=True,
        )


def downgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.alter_column(
            "api_key_hash",
            existing_type=sa.String(length=64),
            nullable=False,
        )
        batch_op.drop_column("password_hash")
        batch_op.drop_column("role")
        batch_op.drop_column("full_name")
