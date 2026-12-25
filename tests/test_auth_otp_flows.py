"""Tests for password reset and non-blocking email verification OTP flows."""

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
import main
import ratelimit
from db.session import get_db
from security import sign_session_payload


def _resp(status_code: int, body: dict | None = None, headers: dict | None = None):
    return SimpleNamespace(
        status_code=status_code,
        headers=headers or {},
        json=lambda: body if body is not None else {},
    )


def test_password_reset_request_generic_and_fallback():
    ratelimit._mem_counters.clear()
    calls: list[tuple[str, dict]] = []

    async def fake_post(path: str, origin: str, json_body: dict, **kwargs):
        calls.append((path, json_body))
        if path == "/email-otp/request-password-reset":
            return _resp(404), {}
        return _resp(200, {"status": True}), {}

    client = TestClient(main.app)
    csrf = main.generate_csrf_token()
    client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
    hdrs = {"X-CSRF-Token": csrf}

    with (
        patch.object(ratelimit, "redis_client", None),
        patch.object(auth, "_post_neon_auth_json", side_effect=fake_post),
    ):
        r = client.post("/auth/password-reset/request", json={"email": "Unknown@Example.com"}, headers=hdrs)
        assert r.status_code == 200, r.text
        assert "6-digit" in r.json()["message"]
        assert calls[0][0] == "/email-otp/request-password-reset"
        assert calls[1][0] == "/forget-password/email-otp"
        assert calls[1][1]["email"] == "unknown@example.com"


def test_password_reset_verify_and_confirm_clears_legacy_hash():
    ratelimit._mem_counters.clear()
    fake_user = SimpleNamespace(email="user@example.com", password_hash="old-bcrypt-hash")
    fake_db = MagicMock()
    fake_db.scalar = AsyncMock(return_value=fake_user)
    fake_db.commit = AsyncMock()
    fake_db.rollback = AsyncMock()

    async def fake_post(path: str, origin: str, json_body: dict, **kwargs):
        if path == "/email-otp/check-verification-otp":
            if json_body.get("otp") != "123456":
                return _resp(400, {"message": "INVALID_OTP"}), {}
            return _resp(200, {"status": True}), {}
        if path == "/email-otp/reset-password":
            return _resp(200, {"status": True}), {}
        return _resp(404), {}

    main.app.dependency_overrides[get_db] = lambda: fake_db
    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        hdrs = {"X-CSRF-Token": csrf}

        with (
            patch.object(ratelimit, "redis_client", None),
            patch.object(auth, "_post_neon_auth_json", side_effect=fake_post),
        ):
            bad = client.post(
                "/auth/password-reset/verify",
                json={"email": "user@example.com", "otp": "000000"},
                headers=hdrs,
            )
            assert bad.status_code == 400
            assert "wrong or expired" in bad.json()["detail"].lower()

            ok = client.post(
                "/auth/password-reset/verify",
                json={"email": "user@example.com", "otp": "123456"},
                headers=hdrs,
            )
            assert ok.status_code == 200
            assert ok.json()["valid"] is True

            done = client.post(
                "/auth/password-reset/confirm",
                json={"email": "user@example.com", "otp": "123456", "new_password": "new-strong-password"},
                headers=hdrs,
            )
            assert done.status_code == 200, done.text
            assert fake_user.password_hash is None
            fake_db.commit.assert_awaited_once()
    finally:
        main.app.dependency_overrides.clear()


def test_email_verification_send_and_confirm_non_blocking():
    ratelimit._mem_counters.clear()
    uid = str(uuid.uuid4())
    unverified_user = {
        "sub": uid,
        "email": "student@example.com",
        "name": "Student",
        "emailVerified": False,
        "role": "authenticated",
    }
    verified_claims = {**unverified_user, "emailVerified": True}
    sent_calls: list[dict] = []

    async def fake_post(path: str, origin: str, json_body: dict, **kwargs):
        sent_calls.append({"path": path, **json_body})
        if path == "/email-otp/send-verification-otp":
            return _resp(200, {"status": True}), {}
        if path == "/email-otp/verify-email":
            if json_body.get("otp") != "654321":
                return _resp(400, {"message": "OTP_EXPIRED"}), {}
            return _resp(200, {"status": True}, headers={"set-auth-jwt": "fresh.jwt.tok"}), {"sid": "new"}
        return _resp(404), {}

    main.app.dependency_overrides[auth.current_user] = lambda: unverified_user
    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        client.cookies.set(
            auth.SESSION_COOKIE_NAME,
            sign_session_payload({"sub": uid, "email": "student@example.com", "jwt": "old.jwt"}),
        )
        hdrs = {"X-CSRF-Token": csrf}

        with (
            patch.object(ratelimit, "redis_client", None),
            patch.object(auth, "_post_neon_auth_json", side_effect=fake_post),
            patch.object(auth, "verify_neon_jwt", return_value=verified_claims),
        ):
            r_send = client.post("/auth/verify-email/send", json={}, headers=hdrs)
            assert r_send.status_code == 200, r_send.text
            assert r_send.json()["status"] == "sent"
            assert sent_calls[0]["type"] == "email-verification"

            r_bad = client.post("/auth/verify-email/confirm", json={"otp": "111111"}, headers=hdrs)
            assert r_bad.status_code == 400
            assert "wrong or expired" in r_bad.json()["detail"].lower()

            r_ok = client.post("/auth/verify-email/confirm", json={"otp": "654321"}, headers=hdrs)
            assert r_ok.status_code == 200, r_ok.text
            assert r_ok.json()["status"] == "verified"
            assert r_ok.json()["user"]["emailVerified"] is True
    finally:
        main.app.dependency_overrides.clear()


def test_frontend_auth_otp_ui_elements_present():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    for needle in (
        'id="auth-forgot-btn"',
        'id="auth-step-reset"',
        'id="auth-reset-otp"',
        'id="auth-reset-password"',
        'id="auth-reset-submit"',
        'id="verify-email-banner"',
        'id="acct-verify-box"',
        'id="acct-send-verify-btn"',
        'id="acct-verify-otp"',
        'id="acct-confirm-verify-btn"',
    ):
        assert needle in html, f"Missing UI element: {needle}"


if __name__ == "__main__":
    test_password_reset_request_generic_and_fallback()
    test_password_reset_verify_and_confirm_clears_legacy_hash()
    test_email_verification_send_and_confirm_non_blocking()
    test_frontend_auth_otp_ui_elements_present()
    print("ALL_AUTH_OTP_FLOW_TESTS_PASSED")
