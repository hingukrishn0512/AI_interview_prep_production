"""add Cloudflare R2 storage columns and 30-day expiry to interview_recordings

Revision ID: a1b2c3d4e5f7
Revises: f7a2b3c4d5e6
Create Date: 2026-12-25 13:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a1b2c3d4e5f7'
down_revision: Union[str, Sequence[str], None] = 'f7a2b3c4d5e6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable R2 storage columns/expiry and allow NULL video_data for R2 recordings."""
    bind = op.get_bind()
    insp = sa.inspect(bind)
    existing_cols = {c['name'] for c in insp.get_columns('interview_recordings')}
    existing_idxs = {i['name'] for i in insp.get_indexes('interview_recordings')}

    if 'storage_key' not in existing_cols:
        op.add_column('interview_recordings', sa.Column('storage_key', sa.String(length=512), nullable=True))
    if 'storage_url' not in existing_cols:
        op.add_column('interview_recordings', sa.Column('storage_url', sa.String(length=1024), nullable=True))
    if 'expires_at' not in existing_cols:
        op.add_column('interview_recordings', sa.Column('expires_at', sa.DateTime(timezone=True), nullable=True))

    if op.f('ix_interview_recordings_storage_key') not in existing_idxs:
        op.create_index(op.f('ix_interview_recordings_storage_key'), 'interview_recordings', ['storage_key'], unique=False)
    if op.f('ix_interview_recordings_expires_at') not in existing_idxs:
        op.create_index(op.f('ix_interview_recordings_expires_at'), 'interview_recordings', ['expires_at'], unique=False)

    op.alter_column('interview_recordings', 'video_data', existing_type=sa.LargeBinary(), nullable=True)


def downgrade() -> None:
    """Drop added R2 storage columns/indexes and restore video_data NOT NULL safely."""
    bind = op.get_bind()
    insp = sa.inspect(bind)
    existing_cols = {c['name'] for c in insp.get_columns('interview_recordings')}
    existing_idxs = {i['name'] for i in insp.get_indexes('interview_recordings')}

    op.execute(sa.text("UPDATE interview_recordings SET video_data = ''::bytea WHERE video_data IS NULL"))
    op.alter_column('interview_recordings', 'video_data', existing_type=sa.LargeBinary(), nullable=False)

    if op.f('ix_interview_recordings_expires_at') in existing_idxs:
        op.drop_index(op.f('ix_interview_recordings_expires_at'), table_name='interview_recordings')
    if op.f('ix_interview_recordings_storage_key') in existing_idxs:
        op.drop_index(op.f('ix_interview_recordings_storage_key'), table_name='interview_recordings')

    if 'expires_at' in existing_cols:
        op.drop_column('interview_recordings', 'expires_at')
    if 'storage_url' in existing_cols:
        op.drop_column('interview_recordings', 'storage_url')
    if 'storage_key' in existing_cols:
        op.drop_column('interview_recordings', 'storage_key')
