"""add google auth columns, privacy consent, and auth_sessions table

Revision ID: f7a2b3c4d5e6
Revises: e6f1a2b3c4d5
Create Date: 2026-12-23 21:25:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f7a2b3c4d5e6'
down_revision: Union[str, Sequence[str], None] = 'e6f1a2b3c4d5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable user columns for Google Sign-In/consent and create auth_sessions."""
    bind = op.get_bind()
    insp = sa.inspect(bind)
    existing_cols = {c['name'] for c in insp.get_columns('users')}
    existing_idxs = {i['name'] for i in insp.get_indexes('users')}
    existing_tables = set(insp.get_table_names())

    if 'google_sub' not in existing_cols:
        op.add_column('users', sa.Column('google_sub', sa.String(length=255), nullable=True))
    if 'display_name' not in existing_cols:
        op.add_column('users', sa.Column('display_name', sa.String(length=120), nullable=True))
    if 'privacy_consent_at' not in existing_cols:
        op.add_column('users', sa.Column('privacy_consent_at', sa.DateTime(timezone=True), nullable=True))
    if op.f('ix_users_google_sub') not in existing_idxs:
        op.create_index(op.f('ix_users_google_sub'), 'users', ['google_sub'], unique=True)

    if 'auth_sessions' not in existing_tables:
        op.create_table(
            'auth_sessions',
            sa.Column('id', sa.UUID(), nullable=False),
            sa.Column('user_id', sa.UUID(), nullable=False),
            sa.Column('jti', sa.String(length=64), nullable=False),
            sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
            sa.Column('revoked_at', sa.DateTime(timezone=True), nullable=True),
            sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
            sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
            sa.PrimaryKeyConstraint('id'),
        )
        op.create_index(op.f('ix_auth_sessions_user_id'), 'auth_sessions', ['user_id'], unique=False)
        op.create_index(op.f('ix_auth_sessions_jti'), 'auth_sessions', ['jti'], unique=True)


def downgrade() -> None:
    """Remove auth_sessions table and added user columns."""
    bind = op.get_bind()
    insp = sa.inspect(bind)
    existing_tables = set(insp.get_table_names())
    if 'auth_sessions' in existing_tables:
        sess_idxs = {i['name'] for i in insp.get_indexes('auth_sessions')}
        if op.f('ix_auth_sessions_jti') in sess_idxs:
            op.drop_index(op.f('ix_auth_sessions_jti'), table_name='auth_sessions')
        if op.f('ix_auth_sessions_user_id') in sess_idxs:
            op.drop_index(op.f('ix_auth_sessions_user_id'), table_name='auth_sessions')
        op.drop_table('auth_sessions')

    existing_cols = {c['name'] for c in insp.get_columns('users')}
    existing_idxs = {i['name'] for i in insp.get_indexes('users')}
    if op.f('ix_users_google_sub') in existing_idxs:
        op.drop_index(op.f('ix_users_google_sub'), table_name='users')
    if 'privacy_consent_at' in existing_cols:
        op.drop_column('users', 'privacy_consent_at')
    if 'display_name' in existing_cols:
        op.drop_column('users', 'display_name')
    if 'google_sub' in existing_cols:
        op.drop_column('users', 'google_sub')
