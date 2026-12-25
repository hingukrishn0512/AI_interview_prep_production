"""Tests for Batch A: JD paste & match, System Design / ML-GenAI / SQL rounds, message feedback, and PDF export."""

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
import project_raw as pr
import ratelimit
from db.session import get_db


def test_jd_seed_in_session_and_resume_gap_node():
    ratelimit._mem_counters.clear()
    uid = uuid.uuid4()
    user = {"sub": str(uid), "email": "jd@example.com"}

    captured_state = {}
    fake_graph = MagicMock()
    fake_graph.update_state = lambda cfg, vals: captured_state.update(vals)

    fake_db = MagicMock()
    fake_db.add = MagicMock()
    fake_db.commit = AsyncMock()
    fake_db.rollback = AsyncMock()

    main.app.dependency_overrides[auth.current_user] = lambda: user
    main.app.dependency_overrides[get_db] = lambda: fake_db
    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)

        with (
            patch.object(ratelimit, "redis_client", None),
            patch.object(main, "require_ready", return_value=None),
            patch.object(main, "compiled_graph", fake_graph),
            patch.object(main, "_find_latest_saved_resume", AsyncMock(return_value=("Python FastAPI PostgreSQL", uuid.uuid4()))),
            patch.object(main, "ensure_user_record", AsyncMock(return_value=uid)),
            patch.object(main, "cleanup_old_sessions", return_value=None),
        ):
            r = client.post(
                "/session",
                data={
                    "company_name": "Stripe",
                    "role": "Backend Engineer",
                    "job_description": "Must know Redis rate limiting, PostgreSQL indexing, and idempotency keys.",
                },
                headers={"X-CSRF-Token": csrf},
            )
            assert r.status_code == 200, r.text
            assert "idempotency keys" in captured_state["job_description"]
    finally:
        main.app.dependency_overrides.clear()

    seen_prompts: list[str] = []

    def fake_llm(prompt: str):
        seen_prompts.append(prompt)
        return SimpleNamespace(content="What matches\n- FastAPI\nWhat to improve\n- Add Redis notes")

    with patch.object(pr, "safe_llm_invoke", side_effect=fake_llm):
        out = pr.resume_gap_node(
            {
                "role": "Backend Engineer",
                "company_name": "Stripe",
                "user_input": "How well does my resume match the JD?",
                "resume_text": "Built FastAPI payment APIs.",
                "job_description": "Requires Kafka, Kubernetes, and Redis.",
            },
            config={"configurable": {"thread_id": "t1"}},
        )
    assert "What matches" in out["final_result"]
    assert "Requires Kafka, Kubernetes, and Redis." in seen_prompts[0]


def test_more_interview_round_types_and_eval_prompts():
    for rtype in ("system_design", "ml_genai", "sql"):
        m = interview_router.StartInterviewIn(
            session_id=str(uuid.uuid4()),
            interview_type=rtype,
            difficulty="medium",
        )
        assert m.interview_type == rtype

    seen_prompts: list[str] = []

    def fake_chat(prompt: str, **kwargs):
        seen_prompts.append(prompt)
        return '{"is_clarification": false, "correctness_score": 82, "communication_score": 80, "feedback": "Good.", "what_was_good": "Clear.", "what_was_missing": "Metrics.", "better_answer": "Add latency numbers.", "spoken_reply": "Good answer."}'

    with patch.object(ie, "_chat_completion", side_effect=fake_chat):
        res = ie.evaluate_and_respond(
            company_name="Datadog",
            role="AI Engineer",
            resume_text="Built RAG pipelines.",
            interview_type="ml_genai",
            turns_history=[],
            current_question="How do you evaluate RAG retrieval quality?",
            candidate_answer="We track recall@k and faithfulness on 80 labeled questions.",
            speech_metrics={"wpm": 130, "filler_count": 0, "pause_count": 0, "communication_score": 85},
            turn_index=2,
            max_turns=6,
            resume_projects=["RAG App"],
            difficulty="medium",
            job_description="Experience with RAG evals and vector DBs.",
        )
    assert res["correctness_score"] == 82
    assert "RAG retrieval quality" in seen_prompts[0]
    assert "Experience with RAG evals and vector DBs." in seen_prompts[0]


def test_message_feedback_endpoint_and_ui_elements():
    uid = uuid.uuid4()
    mid = uuid.uuid4()
    user = {"sub": str(uid), "email": "fb@example.com"}

    fake_db = MagicMock()
    fake_db.scalar = AsyncMock(
        side_effect=[
            SimpleNamespace(id=mid, role="assistant"),
            None,
        ]
    )
    fake_db.add = MagicMock()
    fake_db.commit = AsyncMock()

    main.app.dependency_overrides[auth.current_user] = lambda: user
    main.app.dependency_overrides[get_db] = lambda: fake_db
    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        r = client.post(
            f"/messages/{mid}/feedback",
            json={"rating": 1},
            headers={"X-CSRF-Token": csrf},
        )
        assert r.status_code == 200, r.text
        assert r.json()["rating"] == 1
        fake_db.add.assert_called_once()
        fake_db.commit.assert_awaited_once()
    finally:
        main.app.dependency_overrides.clear()

    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    iv_js = (ROOT / "static" / "interview.js").read_text(encoding="utf-8")
    assert 'id="job-desc"' in html
    assert 'value="system_design"' in html
    assert 'value="ml_genai"' in html
    assert 'value="sql"' in html
    assert "@media print" in html
    assert 'id="iv-export-pdf-btn"' in iv_js


if __name__ == "__main__":
    test_jd_seed_in_session_and_resume_gap_node()
    test_more_interview_round_types_and_eval_prompts()
    test_message_feedback_endpoint_and_ui_elements()
    print("ALL_BATCH_A_TESTS_PASSED")
