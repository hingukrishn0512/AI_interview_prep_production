"""Tests for Batch C: streaks, score timeline, spaced repetition, and adaptive 'Recommended for you' DSA picks."""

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
import dsa_helper as dh
import main
import project_raw as pr
from db.models import DsaProgress
from db.session import get_db


def test_streak_calculation_and_spaced_repetition():
    now = datetime.now(timezone.utc)
    ts = [now, now - timedelta(days=1), now - timedelta(days=2), now - timedelta(days=5)]
    streak, total_days = main._compute_streak_days(ts)
    assert streak == 3 and total_days == 4

    # Broken streak returns 0
    broken, tot2 = main._compute_streak_days([now - timedelta(days=3)])
    assert broken == 0 and tot2 == 1

    # Spaced repetition interval adapts cleanly
    uid = uuid.uuid4()
    existing = DsaProgress(
        user_id=uid,
        topic="Sliding Window",
        attempts=1,
        weak_count=0,
        last_difficulty="Medium",
        last_practiced_at=now - timedelta(days=3),
        next_review_at=now - timedelta(hours=1),
    )
    fake_db = MagicMock()
    fake_db.scalar = AsyncMock(return_value=existing)
    asyncio.run(main._record_dsa_progress(fake_db, uid, "Sliding Window", "Medium", "needs_review"))
    assert existing.weak_count == 1
    assert existing.attempts == 2
    assert (existing.next_review_at - now).total_seconds() <= 86405

    asyncio.run(main._record_dsa_progress(fake_db, uid, "Sliding Window", "Medium", "solved"))
    assert existing.weak_count == 0
    assert (existing.next_review_at - now).total_seconds() >= 4 * 86400


def test_adaptive_recommendation_and_recommended_chip_flow():
    due_rows = [
        {"topic": "Arrays", "is_due": False, "weak_count": 0, "due_in_days": 4, "last_difficulty": "Easy"},
        {"topic": "Sliding Window", "is_due": True, "weak_count": 2, "due_in_days": 0, "last_difficulty": "Medium"},
    ]
    topic, diff, reason = dh.pick_adaptive_topic_unused if hasattr(dh, "pick_adaptive_topic_unused") else dh.pick_adaptive_dsa(due_rows)
    assert topic == "Sliding Window"
    assert diff == "Medium"
    assert "review" in reason.lower()

    # Recommended chip is offered on topic prompt
    step_out = pr.dsa_flow_node({"user_input": "Give me a DSA question"})
    assert step_out["pending_dsa_step"] == "topic"
    assert step_out["chips"][0] == dh.RECOMMENDED_CHIP

    # Clicking Recommended for you jumps directly to a problem without asking 3 steps
    with patch.object(pr, "_generate_leetcode_card_text", return_value="**Title:** #3 Longest Substring"):
        rec_out = pr.dsa_flow_node({
            "user_input": "Recommended for you",
            "recommended_dsa_topic": "Sliding Window",
            "recommended_dsa_difficulty": "Medium",
            "asked_dsa_ids": [],
        })
    assert rec_out["pending_dsa_step"] == ""
    assert rec_out["dsa_topic"] == "Sliding Window"
    assert rec_out["dsa_source"] == "leetcode"
    assert len(rec_out["asked_dsa_ids"]) == 1


def test_progress_summary_endpoint_and_ui_elements():
    uid = uuid.uuid4()
    now = datetime.now(timezone.utc)
    fake_summary = {
        "streak_days": 4,
        "total_practice_days": 6,
        "score_series": [{"id": "1", "date": now.isoformat(), "overall": 82, "correctness": 84}],
        "dsa_reviews": [{"topic": "Sliding Window", "is_due": True, "status_label": "Due today", "attempts": 2}],
        "recommended_dsa": {"topic": "Sliding Window", "difficulty": "Medium", "reason": "Due today"},
    }
    main.app.dependency_overrides[auth.current_user] = lambda: {"sub": str(uid), "email": "prog@example.com"}
    main.app.dependency_overrides[get_db] = lambda: MagicMock()
    try:
        client = TestClient(main.app)
        with patch.object(main, "_build_progress_summary", AsyncMock(return_value=fake_summary)):
            r = client.get("/progress/summary")
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["streak_days"] == 4
            assert body["recommended_dsa"]["topic"] == "Sliding Window"
    finally:
        main.app.dependency_overrides.clear()

    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="home-trend-card"' in html
    assert 'id="home-dsa-list"' in html
    assert "Recommended for you" in html


if __name__ == "__main__":
    test_streak_calculation_and_spaced_repetition()
    test_adaptive_recommendation_and_recommended_chip_flow()
    test_progress_summary_endpoint_and_ui_elements()
    print("ALL_BATCH_C_TESTS_PASSED")
