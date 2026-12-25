"""30-day retention and expiry cleanup helpers for Postgres interview recordings."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging

from sqlalchemy import delete, or_
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from db.models import InterviewRecording

logger = logging.getLogger("interview_coach.storage")


def compute_recording_expiry(base_dt: datetime | None = None) -> datetime:
    days = max(1, int(settings.recording_retention_days or 30))
    now = base_dt or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now + timedelta(days=days)


async def cleanup_expired_recordings_async(db: AsyncSession, limit: int = 100) -> int:
    """Delete Postgres recordings whose 30-day retention window has passed."""
    now = datetime.now(timezone.utc)
    days = max(1, int(settings.recording_retention_days or 30))
    cutoff = now - timedelta(days=days)

    res = await db.execute(
        delete(InterviewRecording).where(
            or_(
                InterviewRecording.expires_at <= now,
                (InterviewRecording.expires_at.is_(None) & (InterviewRecording.created_at <= cutoff)),
            )
        )
    )
    count = int(res.rowcount or 0)
    if count:
        await db.commit()
    return count


def cleanup_expired_recordings_sync(limit: int = 100) -> int:
    """Synchronous retention cleanup used during periodic session maintenance."""
    import psycopg

    now = datetime.now(timezone.utc)
    days = max(1, int(settings.recording_retention_days or 30))
    cutoff = now - timedelta(days=days)

    with psycopg.connect(settings.sync_database_url, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM interview_recordings
                WHERE id IN (
                    SELECT id FROM interview_recordings
                    WHERE expires_at <= %s
                       OR (expires_at IS NULL AND created_at <= %s)
                    LIMIT %s
                )
                """,
                (now, cutoff, limit),
            )
            deleted = cur.rowcount or 0
        conn.commit()
        return int(deleted)
