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


def test_render_production_redirect_origins_and_secure_cookies():
    from fastapi import Response as _Resp
    from starlette.requests import Request as _Req

    render_origin = "https://ai-interview-prep-production.onrender.com"
    with (
        patch.object(auth.settings, "environment", "production"),
        patch.object(auth.settings, "allowed_origins", render_origin + "/"),
        patch.object(auth.settings, "google_redirect_uri", ""),
    ):
        assert auth.settings.parsed_allowed_origins == [render_origin]

        scope = {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "path": "/auth/google/start",
            "headers": [
                (b"host", b"internal-container:10000"),
                (b"x-forwarded-host", b"ai-interview-prep-production.onrender.com"),
                (b"x-forwarded-proto", b"https"),
            ],
        }
        req = _Req(scope)
        assert auth._google_redirect_uri(req) == f"{render_origin}/auth/google/callback"
        assert main._is_trusted_origin(req, render_origin) is True
        assert main._is_trusted_origin(req, "https://evil.example.com") is False

        resp = _Resp()
        auth.set_auth_cookies(
            resp,
            req,
            {"sub": str(uuid.uuid4()), "email": "render@example.com", "name": "Render"},
        )
        cookies = "\n".join(resp.headers.getlist("set-cookie"))
        assert "hr_session=" in cookies
        assert "hr_csrf=" in cookies
        assert "HttpOnly" in cookies
        assert "Secure" in cookies
        assert "SameSite=lax" in cookies


if __name__ == "__main__":
    test_saved_resume_and_session_validation()
    test_google_callback_redirects_to_root()
    test_frontend_post_login_step3_markup()
    test_render_production_redirect_origins_and_secure_cookies()
    print("ALL_POST_LOGIN_SETUP_TESTS_PASSED")
