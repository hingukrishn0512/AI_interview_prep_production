"""Tests for chunked chat SSE streaming (/chat/stream), Thinking indicator, and safe_llm_invoke streaming."""

import json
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
import project_raw as pr
import ratelimit
from db.session import get_db


def _parse_sse(raw_text: str):
    events = []
    for frame in raw_text.replace("\r\n", "\n").split("\n\n"):
        if not frame.strip():
            continue
        ev_name = "message"
        data_lines = []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_safe_llm_invoke_streams_chunks_when_callback_active():
    class _Chunk:
        def __init__(self, text):
            self.content = text

        def __add__(self, other):
            return _Chunk(self.content + other.content)

    fake_llm = MagicMock()
    fake_llm.stream.return_value = iter([_Chunk("Hello "), _Chunk("world"), _Chunk("!")])

    received = []
    with patch.object(pr, "llm", fake_llm):
        # Outside stream_user_output(), safe_llm_invoke does not invoke stream even if callback set
        tok = pr.set_stream_callback(received.append)
        try:
            fake_llm.invoke.return_value = SimpleNamespace(content="classifier_out")
            res_non_stream = pr.safe_llm_invoke("classify")
            assert res_non_stream.content == "classifier_out"
            assert received == []

            # Inside stream_user_output(), streams each chunk and returns assembled response
            with pr.stream_user_output():
                res_stream = pr.safe_llm_invoke("say hi")
            assert res_stream.content == "Hello world!"
            assert received == ["Hello ", "world", "!"]
        finally:
            pr.reset_stream_callback(tok)


def test_chat_stream_endpoint_emits_thinking_chunks_and_done():
    uid = uuid.uuid4()
    session_id = uuid.uuid4()
    saved_id = uuid.uuid4()

    class _FakeDb:
        def __init__(self):
            self.added = []
            self.committed = False

        async def scalars(self, *args, **kwargs):
            return []

        async def rollback(self):
            return None

        def add_all(self, objs):
            self.added.extend(objs)

        async def commit(self):
            self.committed = True

        async def refresh(self, obj, attribute_names=None):
            obj.id = saved_id

    fake_db = _FakeDb()

    async def override_get_db():
        yield fake_db

    fake_graph = MagicMock()
    fake_graph.get_state.return_value = SimpleNamespace(values={"resume_text": "Built FastAPI services."})

    def fake_invoke(inp, config=None):
        pr.emit_stream_chunk("Hello ")
        pr.emit_stream_chunk("candidate!")
        return {
            "final_result": "Hello candidate!",
            "classifier": "general_chat",
            "chips": ["Ask a follow-up"],
        }

    fake_graph.invoke.side_effect = fake_invoke

    ratelimit._mem_counters.clear()
    main.app.dependency_overrides[get_db] = override_get_db
    main.app.dependency_overrides[auth.current_user] = lambda: {"sub": str(uid), "email": "s@example.com"}

    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        with patch.object(ratelimit, "redis_client", None), \
             patch.object(main, "require_ready", return_value=None), \
             patch.object(main, "pr", pr), \
             patch.object(main, "compiled_graph", fake_graph), \
             patch.object(main, "get_owned_session", AsyncMock(return_value=SimpleNamespace(id=session_id))):
            resp = client.post(
                "/chat/stream",
                json={"thread_id": str(session_id), "user_input": "Hi coach"},
                headers={"X-CSRF-Token": csrf},
            )
            assert resp.status_code == 200, resp.text
            assert "text/event-stream" in resp.headers.get("content-type", "")
            events = _parse_sse(resp.text)
            assert events[0] == ("status", {"text": "Thinking..."})
            chunks = [payload["delta"] for name, payload in events if name == "chunk"]
            assert chunks == ["Hello ", "candidate!"]
            done_events = [payload for name, payload in events if name == "done"]
            assert len(done_events) == 1
            assert done_events[0]["final_result"] == "Hello candidate!"
            assert done_events[0]["classifier"] == "general_chat"
            assert done_events[0]["chips"] == ["Ask a follow-up"]
            assert done_events[0]["message_id"] == str(saved_id)
            assert fake_db.committed is True
    finally:
        main.app.dependency_overrides.clear()


def test_chat_stream_rate_limit_and_post_chat_compat():
    uid = uuid.uuid4()
    session_id = uuid.uuid4()

    class _FakeDb:
        async def scalars(self, *args, **kwargs):
            return []

        async def rollback(self):
            return None

        def add_all(self, objs):
            pass

        async def commit(self):
            pass

        async def refresh(self, obj, attribute_names=None):
            obj.id = uuid.uuid4()

    async def override_get_db():
        yield _FakeDb()

    fake_graph = MagicMock()
    fake_graph.get_state.return_value = SimpleNamespace(values={"resume_text": "Python engineer."})
    fake_graph.invoke.side_effect = pr.RateLimitExceeded("429 TPD limit")

    ratelimit._mem_counters.clear()
    main.app.dependency_overrides[get_db] = override_get_db
    main.app.dependency_overrides[auth.current_user] = lambda: {"sub": str(uid), "email": "s@example.com"}

    try:
        client = TestClient(main.app)
        csrf = main.generate_csrf_token()
        client.cookies.set(main.CSRF_COOKIE_NAME, csrf)
        with patch.object(ratelimit, "redis_client", None), \
             patch.object(main, "require_ready", return_value=None), \
             patch.object(main, "pr", pr), \
             patch.object(main, "compiled_graph", fake_graph), \
             patch.object(main, "get_owned_session", AsyncMock(return_value=SimpleNamespace(id=session_id))):
            resp = client.post(
                "/chat/stream",
                json={"thread_id": str(session_id), "user_input": "Hello"},
                headers={"X-CSRF-Token": csrf},
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            assert events[0] == ("status", {"text": "Thinking..."})
            assert events[-1][0] == "error"
            assert events[-1][1]["status"] == 503

            # Legacy /chat remains working
            fake_graph.invoke.side_effect = None
            fake_graph.invoke.return_value = {
                "final_result": "Non-stream reply",
                "classifier": "general_chat",
                "chips": [],
            }
            legacy = client.post(
                "/chat",
                json={"thread_id": str(session_id), "user_input": "Hello"},
                headers={"X-CSRF-Token": csrf},
            )
            assert legacy.status_code == 200, legacy.text
            assert legacy.json()["final_result"] == "Non-stream reply"
    finally:
        main.app.dependency_overrides.clear()


def test_frontend_has_thinking_and_stream_client():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "Thinking..." in html
    assert "thinking-timer" in html
    assert "thinkingBlink" in html
    assert "/chat/stream" in html
    assert "typing-wave" not in html
    assert "thinking-pulse" not in html


if __name__ == "__main__":
    test_safe_llm_invoke_streams_chunks_when_callback_active()
    test_chat_stream_endpoint_emits_thinking_chunks_and_done()
    test_chat_stream_rate_limit_and_post_chat_compat()
    test_frontend_has_thinking_and_stream_client()
    print("ALL_CHAT_STREAMING_TESTS_PASSED")
