"""add dsa_progress table for spaced repetition and adaptive DSA picks

Revision ID: b2c3d4e5f6a8
Revises: a1b2c3d4e5f7
Create Date: 2026-12-25 14:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b2c3d4e5f6a8'
down_revision: Union[str, Sequence[str], None] = 'a1b2c3d4e5f7'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create dsa_progress table for spaced repetition scheduling."""
    bind = op.get_bind()
    insp = sa.inspect(bind)
    existing_tables = set(insp.get_table_names())
    if 'dsa_progress' not in existing_tables:
        op.create_table(
            'dsa_progress',
            sa.Column('id', sa.UUID(), nullable=False),
            sa.Column('user_id', sa.UUID(), nullable=False),
            sa.Column('topic', sa.String(length=60), nullable=False),
            sa.Column('attempts', sa.Integer(), server_default='1', nullable=False),
            sa.Column('weak_count', sa.Integer(), server_default='0', nullable=False),
            sa.Column('last_difficulty', sa.String(length=20), server_default='Medium', nullable=False),
            sa.Column('last_practiced_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
            sa.Column('next_review_at', sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
            sa.PrimaryKeyConstraint('id'),
            sa.UniqueConstraint('user_id', 'topic', name='uq_dsa_progress_user_topic'),
        )
        op.create_index(op.f('ix_dsa_progress_user_id'), 'dsa_progress', ['user_id'], unique=False)
        op.create_index(op.f('ix_dsa_progress_next_review_at'), 'dsa_progress', ['next_review_at'], unique=False)


def downgrade() -> None:
    """Drop dsa_progress table cleanly."""
    bind = op.get_bind()
    insp = sa.inspect(bind)
    if 'dsa_progress' in set(insp.get_table_names()):
        idxs = {i['name'] for i in insp.get_indexes('dsa_progress')}
        if op.f('ix_dsa_progress_next_review_at') in idxs:
            op.drop_index(op.f('ix_dsa_progress_next_review_at'), table_name='dsa_progress')
        if op.f('ix_dsa_progress_user_id') in idxs:
            op.drop_index(op.f('ix_dsa_progress_user_id'), table_name='dsa_progress')
        op.drop_table('dsa_progress')
