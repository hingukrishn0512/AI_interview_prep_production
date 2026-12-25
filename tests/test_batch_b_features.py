"""Tests for Batch B: camera coaching replacement and Pyodide Python test runner."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid
from unittest.mock import patch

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
import project_raw as pr
import ratelimit


def test_camera_coaching_copy_and_proctor_replacement():
    proctor_js = (ROOT / "static" / "proctor.js").read_text(encoding="utf-8")
    iv_js = (ROOT / "static" / "interview.js").read_text(encoding="utf-8")
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

    assert "eye_contact" in proctor_js
    assert "head_posture" in proctor_js
    assert "framing_off" in proctor_js
    assert "paste_detected" not in proctor_js
    assert "multiple_faces" not in proctor_js
    assert "Camera &amp; Presence Coaching" in iv_js
    assert "Presence:" in html and "Presence:" in iv_js


def test_dsa_test_cases_endpoint_and_pyodide_harness():
    assert "worker-src 'self' blob:" in main._CSP_HEADER
    worker_js = (ROOT / "static" / "pyodide_worker.js").read_text(encoding="utf-8")
    assert "_run_dsa_suite" in worker_js

    # Verify the embedded Python harness in pyodide_worker.js actually runs and catches pass/fail cleanly
    start = worker_js.index("const HARNESS_PY = `") + len("const HARNESS_PY = `")
    end = worker_js.index("`;", start)
    harness_code = worker_js[start:end]
    ns = {}
    exec(harness_code, ns)
    cases = [
        {"input_label": "nums=[2,7,11,15], target=9", "args": [[2, 7, 11, 15], 9], "expected": [0, 1]},
        {"input_label": "nums=[3,3], target=6", "args": [[3, 3], 6], "expected": [0, 1]},
    ]
    user_buggy = "def two_sum(nums, target):\n    return [0, 0]\n"
    res = json.loads(ns["_run_dsa_suite"](user_buggy, "two_sum", json.dumps(cases)))
    assert res["passed"] == 0 and res["total"] == 2 and len(res["failures"]) == 2

    user_ok = (
        "def two_sum(nums, target):\n"
        "    seen = {}\n"
        "    for i, n in enumerate(nums):\n"
        "        if target - n in seen: return [seen[target - n], i]\n"
        "        seen[n] = i\n"
    )
    res_ok = json.loads(ns["_run_dsa_suite"](user_ok, "two_sum", json.dumps(cases)))
    assert res_ok["passed"] == 2 and res_ok["total"] == 2 and not res_ok["failures"]

    # Endpoint test
    uid = uuid.uuid4()
    main.app.dependency_overrides[auth.current_user] = lambda: {"sub": str(uid), "email": "py@example.com"}
    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        sample_resp = json.dumps({
            "fn_name": "two_sum",
            "starter_code": "def two_sum(nums, target):\n    pass",
            "cases": cases,
        })
        with (
            patch.object(ratelimit, "redis_client", None),
            patch.object(main, "require_ready", return_value=None),
            patch.object(main, "pr", pr),
            patch.object(pr, "safe_llm_invoke", return_value=SimpleNamespace(content=sample_resp)),
        ):
            r = client.post(
                "/dsa/test-cases",
                json={"title": "Two Sum", "problem_text": "Find two indices summing to target."},
                headers={"X-CSRF-Token": csrf},
            )
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["fn_name"] == "two_sum"
            assert len(body["cases"]) == 2
    finally:
        main.app.dependency_overrides.clear()


if __name__ == "__main__":
    test_camera_coaching_copy_and_proctor_replacement()
    test_dsa_test_cases_endpoint_and_pyodide_harness()
    print("ALL_BATCH_B_TESTS_PASSED")
