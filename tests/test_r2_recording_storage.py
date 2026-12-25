"""Tests for Postgres video recording storage, range streaming, and 30-day auto-deletion."""

import asyncio
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")
os.environ.setdefault("CHECKPOINT_URL", "postgresql://test:test@localhost/test")
os.environ.setdefault("NEON_AUTH_URL", "https://example.neonauth.test/neondb/auth")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault("APP_SECRET_KEY", "test-app-secret-key-for-unit-tests-only")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

import auth
import interview_router
import main
import ratelimit
import recording_storage as rs
from db.session import get_db


def test_postgres_upload_sets_30day_expiry_and_streams_range():
    ratelimit._mem_counters.clear()
    uid = uuid.uuid4()
    iid = uuid.uuid4()
    sid = uuid.uuid4()
    user = {"sub": str(uid), "email": "vid@example.com"}

    captured_recs = []
    mock_interview = SimpleNamespace(
        id=iid,
        session_id=sid,
        interview_type="mixed",
        difficulty="medium",
        session=SimpleNamespace(title="Backend Engineer Mock"),
    )

    def fake_add(rec):
        rec.created_at = datetime.now(timezone.utc)
        captured_recs.append(rec)

    async def fake_refresh(rec, attribute_names=None):
        rec.created_at = datetime.now(timezone.utc)

    fake_db = MagicMock()
    fake_db.add = fake_add
    fake_db.commit = AsyncMock()
    fake_db.rollback = AsyncMock()
    fake_db.refresh = fake_refresh

    main.app.dependency_overrides[auth.current_user] = lambda: user
    main.app.dependency_overrides[get_db] = lambda: fake_db
    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        hdrs = {"X-CSRF-Token": csrf}

        payload = b"WEBM" + (b"0123456789ABCDEF" * 40)
        with (
            patch.object(ratelimit, "redis_client", None),
            patch.object(interview_router, "_get_owned_interview", AsyncMock(return_value=mock_interview)),
        ):
            r = client.post(
                f"/interview/{iid}/recording",
                files={"video": ("interview.webm", payload, "video/webm")},
                data={"duration_sec": "18.5"},
                headers=hdrs,
            )
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["expires_at"] is not None
            assert len(captured_recs) == 1
            rec = captured_recs[0]
            assert rec.video_data == payload
            assert rec.expires_at is not None

            fake_db.scalar = AsyncMock(return_value=rec)
            r_range = client.get(f"/recordings/{rec.id}/video", headers={"Range": "bytes=4-19"})
            assert r_range.status_code == 206, r_range.text
            assert r_range.content == payload[4:20]
            assert r_range.headers["Content-Range"] == f"bytes 4-19/{len(payload)}"

            rec.expires_at = datetime.now(timezone.utc) - timedelta(days=1)
            r_expired = client.get(f"/recordings/{rec.id}/video")
            assert r_expired.status_code == 404
    finally:
        main.app.dependency_overrides.clear()


def test_30day_retention_calculation_and_cleanup():
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    exp = rs.compute_recording_expiry(base)
    assert exp == base + timedelta(days=30)

    fake_db = MagicMock()
    fake_db.execute = AsyncMock(return_value=SimpleNamespace(rowcount=3))
    fake_db.commit = AsyncMock()
    deleted = asyncio.run(rs.cleanup_expired_recordings_async(fake_db))
    assert deleted == 3
    fake_db.commit.assert_awaited_once()

    privacy_html = main.privacy_page().body.decode("utf-8")
    assert "30 days" in privacy_html
    assert "Cloudflare R2" not in privacy_html


if __name__ == "__main__":
    test_postgres_upload_sets_30day_expiry_and_streams_range()
    test_30day_retention_calculation_and_cleanup()
    print("ALL_RECORDING_RETENTION_TESTS_PASSED")
