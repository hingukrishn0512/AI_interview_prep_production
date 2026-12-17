"""add mock interview, turn, and proctor event tables

Revision ID: c4d9e1f2a3b4
Revises: b3c8d4e5f6a1
Create Date: 2026-12-17 20:55:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c4d9e1f2a3b4'
down_revision: Union[str, Sequence[str], None] = 'b3c8d4e5f6a1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create mock_interviews, interview_turns, and proctor_events tables."""
    op.create_table(
        'mock_interviews',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('session_id', sa.UUID(), nullable=False),
        sa.Column('user_id', sa.UUID(), nullable=False),
        sa.Column('interview_type', sa.String(length=50), nullable=False),
        sa.Column('status', sa.String(length=20), nullable=False),
        sa.Column('question_count', sa.Integer(), nullable=False),
        sa.Column('overall_score', sa.Integer(), nullable=True),
        sa.Column('correctness_score', sa.Integer(), nullable=True),
        sa.Column('confidence_score', sa.Integer(), nullable=True),
        sa.Column('communication_score', sa.Integer(), nullable=True),
        sa.Column('integrity_score', sa.Integer(), nullable=False),
        sa.Column('summary_feedback', sa.Text(), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('ended_at', sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['session_id'], ['sessions.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_mock_interviews_session_id'), 'mock_interviews', ['session_id'], unique=False)
    op.create_index(op.f('ix_mock_interviews_user_id'), 'mock_interviews', ['user_id'], unique=False)

    op.create_table(
        'interview_turns',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('interview_id', sa.UUID(), nullable=False),
        sa.Column('turn_index', sa.Integer(), nullable=False),
        sa.Column('question_text', sa.Text(), nullable=False),
        sa.Column('transcript', sa.Text(), nullable=True),
        sa.Column('duration_sec', sa.Float(), nullable=True),
        sa.Column('wpm', sa.Integer(), nullable=True),
        sa.Column('filler_count', sa.Integer(), nullable=True),
        sa.Column('pause_count', sa.Integer(), nullable=True),
        sa.Column('audio_stability', sa.Integer(), nullable=True),
        sa.Column('correctness_score', sa.Integer(), nullable=True),
        sa.Column('confidence_score', sa.Integer(), nullable=True),
        sa.Column('communication_score', sa.Integer(), nullable=True),
        sa.Column('feedback_text', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['interview_id'], ['mock_interviews.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_interview_turns_interview_id'), 'interview_turns', ['interview_id'], unique=False)

    op.create_table(
        'proctor_events',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('interview_id', sa.UUID(), nullable=False),
        sa.Column('event_type', sa.String(length=50), nullable=False),
        sa.Column('severity', sa.String(length=20), nullable=False),
        sa.Column('detail', sa.String(length=255), nullable=True),
        sa.Column('duration_ms', sa.Integer(), nullable=True),
        sa.Column('occurred_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['interview_id'], ['mock_interviews.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_proctor_events_interview_id'), 'proctor_events', ['interview_id'], unique=False)


def downgrade() -> None:
    """Drop mock_interviews, interview_turns, and proctor_events tables."""
    op.drop_index(op.f('ix_proctor_events_interview_id'), table_name='proctor_events')
    op.drop_table('proctor_events')
    op.drop_index(op.f('ix_interview_turns_interview_id'), table_name='interview_turns')
    op.drop_table('interview_turns')
    op.drop_index(op.f('ix_mock_interviews_user_id'), table_name='mock_interviews')
    op.drop_index(op.f('ix_mock_interviews_session_id'), table_name='mock_interviews')
    op.drop_table('mock_interviews')
