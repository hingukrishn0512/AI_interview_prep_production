"""Tests for global daily AI budget cap, provider rate-limit retries, and interview retry UI."""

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
import interview_engine as ie
import interview_router
import main
import ratelimit
from db.session import get_db


def test_global_daily_ai_cap():
    ratelimit._mem_counters.clear()
    u1 = {"sub": str(uuid.uuid4()), "email": "u1@example.com"}
    u2 = {"sub": str(uuid.uuid4()), "email": "u2@example.com"}

    main.app.dependency_overrides[main.current_user] = lambda: u1
    main.app.dependency_overrides[get_db] = lambda: MagicMock(rollback=AsyncMock())
    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        hdrs = {"X-CSRF-Token": csrf}

        with (
            patch.object(ratelimit.settings, "global_ai_daily_limit", 2),
            patch.object(ratelimit, "redis_client", None),
            patch.object(main, "require_ready", return_value=None),
            patch.object(main, "get_owned_session", AsyncMock(return_value=SimpleNamespace(id=uuid.uuid4()))),
            patch.object(main, "compiled_graph", None),
        ):
            # Requests 1 & 2 pass global cap (hitting mocked graph 500 only after passing dependencies)
            for idx, user in enumerate((u1, u2), 1):
                main.app.dependency_overrides[main.current_user] = lambda u=user: u
                r = client.post(
                    "/chat",
                    json={"thread_id": str(uuid.uuid4()), "user_input": f"hi {idx}"},
                    headers=hdrs,
                )
                assert r.status_code != 503 or "shared AI usage limit" not in r.text, r.text

            # Request 3 from another user hits global cap -> 503 with Retry-After
            r3 = client.post(
                "/chat",
                json={"thread_id": str(uuid.uuid4()), "user_input": "hi 3"},
                headers=hdrs,
            )
            assert r3.status_code == 503, r3.text
            assert "shared AI usage limit" in r3.json()["detail"]
            assert "Retry-After" in r3.headers
    finally:
        main.app.dependency_overrides.clear()
        ratelimit._mem_counters.clear()


def test_provider_retry_and_quota_fail_fast():
    attempts = {"n": 0}

    def flaky_call():
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("Error 429: rate limit reached")
        return "recovered"

    with patch.object(ie.time, "sleep", return_value=None) as sleep_mock:
        assert ie._call_with_retry(flaky_call, max_retries=3, base_delay=0.1) == "recovered"
        assert attempts["n"] == 2
        assert sleep_mock.call_count == 1

    # Quota exhaustion fails immediately without sleeping
    def daily_quota_call():
        raise RuntimeError("429 Too Many Requests: tokens per day (TPD) limit reached")

    with patch.object(ie.time, "sleep", return_value=None) as sleep_mock:
        try:
            ie._call_with_retry(daily_quota_call, max_retries=3, base_delay=0.1)
            raise AssertionError("Expected ProviderRateLimitError")
        except ie.ProviderRateLimitError as exc:
            assert "daily limit" in str(exc).lower()
            assert sleep_mock.call_count == 0


def test_interview_answer_rate_limit_returns_503_with_retry():
    ratelimit._mem_counters.clear()
    uid = uuid.uuid4()
    fake_user = {"sub": str(uid), "email": "iv@example.com"}
    fake_interview = SimpleNamespace(
        id=uuid.uuid4(),
        status="in_progress",
        interview_type="mixed",
        difficulty="medium",
        session=SimpleNamespace(),
        turns=[SimpleNamespace(id=uuid.uuid4(), turn_index=1, question_text="Tell me about yourself.")],
    )

    main.app.dependency_overrides[auth.current_user] = lambda: fake_user
    main.app.dependency_overrides[get_db] = lambda: MagicMock(rollback=AsyncMock())
    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        with (
            patch.object(interview_router, "_get_owned_interview", AsyncMock(return_value=fake_interview)),
            patch.object(interview_router, "_load_session_context", AsyncMock(return_value=("Acme", "SWE", "Resume", ""))),
            patch.object(interview_router, "_get_cached_projects", return_value=[]),
            patch.object(ie, "evaluate_and_respond", side_effect=ie.ProviderRateLimitError("rate limited")),
        ):
            r = client.post(
                f"/interview/{fake_interview.id}/answer",
                data={"transcript_override": "I built an API service in Python."},
                headers={"X-CSRF-Token": csrf},
            )
            assert r.status_code == 503, r.text
            assert r.headers.get("Retry-After") == "15"
            assert "Retry" in r.json()["detail"]
    finally:
        main.app.dependency_overrides.clear()


def test_frontend_retry_hooks_present():
    iv_js = (ROOT / "static" / "interview.js").read_text(encoding="utf-8")
    assert "pendingRetryAnswerForm" in iv_js
    assert "iv-retry-answer-btn" in iv_js

    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "retry-btn" in html


if __name__ == "__main__":
    test_global_daily_ai_cap()
    test_provider_retry_and_quota_fail_fast()
    test_interview_answer_rate_limit_returns_503_with_retry()
    test_frontend_retry_hooks_present()
    print("ALL_RELIABILITY_CAP_TESTS_PASSED")
