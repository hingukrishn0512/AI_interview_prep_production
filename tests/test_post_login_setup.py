"""Automated tests for post-login Step 3 setup validation, saved resume reuse, and UI hooks."""

import asyncio
import os
from pathlib import Path
import sys
import uuid
from types import SimpleNamespace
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
from db.session import get_db


def _dummy_db():
    db = MagicMock()
    db.scalars = AsyncMock(return_value=[])
    db.scalar = AsyncMock(return_value=None)
    db.add = MagicMock()
    db.commit = AsyncMock()
    db.rollback = AsyncMock()
    return db


def test_saved_resume_and_session_validation():
    test_uid = str(uuid.uuid4())
    fake_user = {"sub": test_uid, "email": "tester@example.com", "name": "Tester"}

    main.app.dependency_overrides[main.current_user] = lambda: fake_user
    main.app.dependency_overrides[main.session_per_hour] = lambda: fake_user
    main.app.dependency_overrides[get_db] = _dummy_db

    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        csrf_hdr = {"X-CSRF-Token": csrf}

        # 1. GET /resume/saved when none vs saved
        with patch.object(main, "_find_latest_saved_resume", AsyncMock(return_value=(None, None))):
            r_none = client.get("/resume/saved")
            assert r_none.status_code == 200, r_none.text
            assert r_none.json() == {"has_saved_resume": False, "source_title": None}

        with patch.object(main, "_find_latest_saved_resume", AsyncMock(return_value=("Experienced backend engineer", "SWE @ Acme"))):
            r_yes = client.get("/resume/saved")
            assert r_yes.status_code == 200, r_yes.text
            assert r_yes.json() == {"has_saved_resume": True, "source_title": "SWE @ Acme"}

        # 2. POST /session validation errors (mock graph ready + no-op cleanup)
        fake_graph = MagicMock()
        with (
            patch.object(main, "is_ready", return_value=True),
            patch.object(main, "require_ready", return_value=None),
            patch.object(main, "cleanup_old_sessions", return_value=None),
            patch.object(main, "drop_thread", return_value=None),
            patch.object(main, "ensure_user_record", AsyncMock(return_value=uuid.UUID(test_uid))),
            patch.object(main, "compiled_graph", fake_graph),
        ):
            # Missing company / role
            r_blank = client.post("/session", data={"company_name": "   ", "role": "SWE"}, headers=csrf_hdr)
            assert r_blank.status_code == 400, r_blank.text
            assert "Company and role" in r_blank.json()["detail"]

            # Missing resume AND no saved resume
            with patch.object(main, "_find_latest_saved_resume", AsyncMock(return_value=(None, None))):
                r_no_res = client.post("/session", data={"company_name": "Acme", "role": "SWE"}, headers=csrf_hdr)
                assert r_no_res.status_code == 400, r_no_res.text
                assert "resume PDF" in r_no_res.json()["detail"]

            # Wrong extension (.txt)
            r_bad_ext = client.post(
                "/session",
                data={"company_name": "Acme", "role": "SWE"},
                files={"resume": ("notes.txt", b"hello", "text/plain")},
                headers=csrf_hdr,
            )
            assert r_bad_ext.status_code == 400, r_bad_ext.text
            assert ".pdf" in r_bad_ext.json()["detail"]

            # Oversized (> 5 MB)
            big_pdf = b"%PDF-" + (b"0" * (main.MAX_RESUME_BYTES + 10))
            r_big = client.post(
                "/session",
                data={"company_name": "Acme", "role": "SWE"},
                files={"resume": ("big.pdf", big_pdf, "application/pdf")},
                headers=csrf_hdr,
            )
            assert r_big.status_code == 413, r_big.text
            assert "5 MB" in r_big.json()["detail"]

            # Reuse saved resume when no file is uploaded
            with patch.object(
                main,
                "_find_latest_saved_resume",
                AsyncMock(return_value=("Saved Python Developer Resume Text", "Backend @ OldCo")),
            ):
                r_ok = client.post("/session", data={"company_name": "Acme", "role": "Backend Engineer"}, headers=csrf_hdr)
                assert r_ok.status_code == 200, r_ok.text
                body = r_ok.json()
                assert uuid.UUID(body["thread_id"])
                assert fake_graph.update_state.called
                seeded = fake_graph.update_state.call_args.args[1]
                assert seeded["company_name"] == "Acme"
                assert seeded["role"] == "Backend Engineer"
                assert seeded["resume_text"] == "Saved Python Developer Resume Text"
    finally:
        main.app.dependency_overrides.clear()


def test_google_callback_redirects_to_root():
    src = (ROOT / "auth.py").read_text(encoding="utf-8")
    assert 'RedirectResponse("/", status_code=302)' in src
    assert 'RedirectResponse("/?view=home"' not in src


def test_frontend_post_login_step3_markup():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert '<svg class="account-chevron"' in html
    assert '<span class="account-chevron">⌄</span>' not in html
    assert 'id="resume-drop-box"' in html
    assert 'id="setup-missing-msg"' in html
    assert 'id="start-btn" disabled' in html
    assert 'await enterApp(true)' not in html
    assert 'targetView === "home"' not in html
    assert '<a href="/privacy">Privacy</a>' in html
    assert '<a href="/terms">Terms</a>' in html
    assert "role-doodle-svg" in html
    assert "#FFC857" in html
    assert "hrMicPulse" in html
    assert "hrSkelShimmer" in html
    assert "view-entering" in html
    assert "animateHomeScoresOnce" in html
    assert "prefers-reduced-motion" in html

    iv_js = (ROOT / "static" / "interview.js").read_text(encoding="utf-8")
    assert "hr-skel-rec-card" in iv_js
    assert "#FFC857" in iv_js


def test_public_privacy_and_terms_and_delete_error():
    client = TestClient(main.app)
    r_priv = client.get("/privacy")
    assert r_priv.status_code == 200, r_priv.text
    for expected in (
        "solankikrishn965@gmail.com",
        "Render",
        "Neon PostgreSQL",
        "Redis",
        "Groq",
        "Tavily",
        "edge-tts",
        "fonts.googleapis.com",
        "cdn.jsdelivr.net",
        "storage.googleapis.com",
        "7 days",
        "backups",
        "warm-up",
    ):
        assert expected in r_priv.text, f"Missing {expected!r} in /privacy"

    r_terms = client.get("/terms")
    assert r_terms.status_code == 200, r_terms.text
    assert "solankikrishn965@gmail.com" in r_terms.text
    assert "150 chat messages per day" in r_terms.text

    # Account deletion must return 500 and roll back if checkpoint deletion fails
    test_uid = uuid.uuid4()
    fake_user = {"sub": str(test_uid), "email": "delcheck@example.com", "name": "DelCheck"}
    db = _dummy_db()
    db.scalars = AsyncMock(return_value=[uuid.uuid4()])

    main.app.dependency_overrides[auth.current_user] = lambda: fake_user
    main.app.dependency_overrides[get_db] = lambda: db
    try:
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        with patch.object(
            main,
            "delete_threads_checkpoints_strict",
            side_effect=RuntimeError("checkpoint DB unreachable"),
        ):
            r_fail = client.delete("/auth/account", headers={"X-CSRF-Token": csrf})
            assert r_fail.status_code == 500, r_fail.text
            assert "Could not completely delete your account" in r_fail.json()["detail"]
            assert db.rollback.await_count >= 1
            assert db.commit.await_count == 0
    finally:
        main.app.dependency_overrides.clear()


def test_render_production_redirect_origins_and_secure_cookies():
    from fastapi import HTTPException as _HTTPException, Response as _Resp
    from starlette.requests import Request as _Req

    render_origin = "https://ai-interview-prep-production.onrender.com"
    expected_redirect = f"{render_origin}/auth/google/callback"
    fake_headers = [
        (b"host", b"evil-host.attacker.test"),
        (b"x-forwarded-host", b"evil-proxy.attacker.test"),
        (b"x-forwarded-proto", b"http"),
    ]
    fake_req = _Req({"type": "http", "method": "GET", "scheme": "http", "path": "/auth/google/start", "headers": fake_headers})

    # 1. Production with valid GOOGLE_REDIRECT_URI + ALLOWED_ORIGINS must ignore fake x-forwarded-host & Host
    with (
        patch.object(auth.settings, "environment", "production"),
        patch.object(auth.settings, "allowed_origins", render_origin + "/"),
        patch.object(auth.settings, "google_redirect_uri", expected_redirect),
    ):
        assert auth.settings.parsed_allowed_origins == [render_origin]
        assert auth._google_redirect_uri(fake_req) == expected_redirect
        assert auth._origin_for_neon(fake_req) == render_origin
        assert main._is_trusted_origin(fake_req, render_origin) is True
        assert main._is_trusted_origin(fake_req, "https://evil-proxy.attacker.test") is False
        assert main._is_trusted_origin(fake_req, "https://evil-host.attacker.test") is False

        # Cookies must still be Secure + HttpOnly + SameSite=lax in production even if proto header is http
        resp = _Resp()
        auth.set_auth_cookies(
            resp,
            fake_req,
            {"sub": str(uuid.uuid4()), "email": "render@example.com", "name": "Render"},
        )
        cookies = "\n".join(resp.headers.getlist("set-cookie"))
        assert "hr_session=" in cookies
        assert "hr_csrf=" in cookies
        assert "HttpOnly" in cookies
        assert "Secure" in cookies
        assert "SameSite=lax" in cookies

        # Middleware blocks spoofed Host / X-Forwarded-Host origin in production
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        r_blocked = client.post(
            "/auth/logout",
            headers={
                "Host": "evil-host.attacker.test",
                "X-Forwarded-Host": "evil-proxy.attacker.test",
                "Origin": "https://evil-proxy.attacker.test",
                "X-CSRF-Token": csrf,
            },
        )
        assert r_blocked.status_code == 403, r_blocked.text

    # 2. Missing GOOGLE_REDIRECT_URI in production fails clearly (even with fake x-forwarded-host present)
    with (
        patch.object(auth.settings, "environment", "production"),
        patch.object(auth.settings, "allowed_origins", render_origin),
        patch.object(auth.settings, "google_client_id", "test-client-id"),
        patch.object(auth.settings, "google_client_secret", "test-client-secret"),
        patch.object(auth.settings, "google_redirect_uri", ""),
    ):
        try:
            auth._google_redirect_uri(fake_req)
            raise AssertionError("Expected HTTPException when GOOGLE_REDIRECT_URI is missing in production")
        except _HTTPException as exc:
            assert exc.status_code == 500
            assert "GOOGLE_REDIRECT_URI" in exc.detail

        client = TestClient(main.app)
        r_start = client.get(
            "/auth/google/start",
            headers={"Host": "evil-host.attacker.test", "X-Forwarded-Host": "evil-proxy.attacker.test"},
            follow_redirects=False,
        )
        assert r_start.status_code == 500
        assert "GOOGLE_REDIRECT_URI" in r_start.json()["detail"]

    # 3. Missing ALLOWED_ORIGINS in production fails clearly
    with (
        patch.object(auth.settings, "environment", "production"),
        patch.object(auth.settings, "allowed_origins", ""),
        patch.object(auth.settings, "google_redirect_uri", expected_redirect),
    ):
        for fn in (lambda: auth._origin_for_neon(fake_req), lambda: main._is_trusted_origin(fake_req, render_origin)):
            try:
                fn()
                raise AssertionError("Expected HTTPException when ALLOWED_ORIGINS is missing in production")
            except _HTTPException as exc:
                assert exc.status_code == 500
                assert "ALLOWED_ORIGINS" in exc.detail

        client = TestClient(main.app)
        r_post = client.post(
            "/auth/logout",
            headers={"Origin": "https://evil-proxy.attacker.test", "X-Forwarded-Host": "evil-proxy.attacker.test"},
        )
        assert r_post.status_code == 500
        assert "ALLOWED_ORIGINS" in r_post.json()["detail"]


if __name__ == "__main__":
    test_saved_resume_and_session_validation()
    test_google_callback_redirects_to_root()
    test_frontend_post_login_step3_markup()
    test_render_production_redirect_origins_and_secure_cookies()
    test_public_privacy_and_terms_and_delete_error()
    print("ALL_POST_LOGIN_SETUP_TESTS_PASSED")
