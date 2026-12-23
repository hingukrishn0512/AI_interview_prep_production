"""add difficulty column to mock_interviews

Revision ID: d5e0f2a3b4c5
Revises: c4d9e1f2a3b4
Create Date: 2026-12-23 12:42:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd5e0f2a3b4c5'
down_revision: Union[str, Sequence[str], None] = 'c4d9e1f2a3b4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add difficulty column to mock_interviews."""
    op.add_column(
        'mock_interviews',
        sa.Column('difficulty', sa.String(length=20), server_default='medium', nullable=False),
    )


def downgrade() -> None:
    """Remove difficulty column from mock_interviews."""
    op.drop_column('mock_interviews', 'difficulty')
