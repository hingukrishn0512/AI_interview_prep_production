"""make users.password_hash nullable for Neon Auth

Revision ID: b3c8d4e5f6a1
Revises: 7699c23a2a45
Create Date: 2026-12-16 13:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b3c8d4e5f6a1'
down_revision: Union[str, Sequence[str], None] = '7699c23a2a45'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Allow NULL password_hash since Neon Auth manages credentials."""
    op.alter_column(
        'users',
        'password_hash',
        existing_type=sa.String(length=255),
        nullable=True,
    )


def downgrade() -> None:
    """Revert password_hash to NOT NULL (fails if NULL rows exist)."""
    op.alter_column(
        'users',
        'password_hash',
        existing_type=sa.String(length=255),
        nullable=False,
    )
