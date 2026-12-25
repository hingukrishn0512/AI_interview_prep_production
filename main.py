import os
import io
import hmac
import uuid
import time
import asyncio
import logging
import tempfile
import threading
from html import escape as html_escape
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sqlalchemy import select, delete
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession
import structlog


from auth import CSRF_COOKIE_NAME, SESSION_COOKIE_NAME, router as auth_router, current_user, ensure_user_record
from config import settings
from db.models import User, ChatSession, Message
from db.session import get_db
from interview_router import router as interview_router
from logging_setup import setup_logging
from ratelimit import chat_per_day, chat_per_minute, global_ai_per_day, session_per_hour
from security import generate_csrf_token, is_https_request


setup_logging()
logger = logging.getLogger("interview_coach.api")
metrics_log = structlog.get_logger("interview_coach.metrics")

MAX_RESUME_BYTES = 5 * 1024 * 1024  # 5 MB
SESSION_MAX_AGE_SECONDS = 7 * 24 * 60 * 60  # sessions inactive for 7 days get cleaned up
PURGE_EVERY_SECONDS = 60 * 60               # run the cleanup query at most once an hour
_last_purge = 0.0

# ----------------------------------------------------
# The heavy part (importing project_raw = LangChain/LangGraph, then building
# the graph) runs in a BACKGROUND thread. The web server starts answering
# requests within a second or two, so the page and /health work immediately
# while the AI engine is still loading.
# ----------------------------------------------------
pr = None               # the project_raw module, once imported
compiled_graph = None   # the compiled LangGraph graph
load_error = None



def _load_in_background():
    global pr, compiled_graph, load_error
    try:
        import project_raw

        # CHECKPOINT_URL (if set) overrides DATABASE_URL; both are normalized to
        # plain postgresql:// with sslmode=require for psycopg.
        checkpoint_url = settings.sync_database_url

        graph = project_raw.create_graph(checkpoint_url)

        compiled_graph = graph
        pr = project_raw
        logger.info("Graph is ready")

    except Exception as e:
        load_error = e
        logger.exception("Graph failed to build: %s", e)



threading.Thread(target=_load_in_background, daemon=True).start()


def is_ready():
    return pr is not None and compiled_graph is not None


def require_ready():
    if load_error is not None:
        raise HTTPException(
            status_code=500,
            detail="The AI engine failed to start. Please try again later.",
        )
    if not is_ready():
        raise HTTPException(
            status_code=503,
            detail="The server is still warming up. Please try again in a few seconds.",
        )


app = FastAPI(
    title="HireReady API",
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)
app.include_router(auth_router)
app.include_router(interview_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.parsed_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-CSRF-Token", "X-Admin-Secret", "Authorization", "X-Request-ID"],
)

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self' https://cdn.jsdelivr.net https://storage.googleapis.com; "
    "frame-ancestors 'none'; "
    "object-src 'none'; "
    "base-uri 'self'"
)


def _is_trusted_origin(request: Request, origin_header: str) -> bool:
    clean = origin_header.strip().rstrip("/")
    if settings.is_production:
        allowed = settings.parsed_allowed_origins
        if not allowed:
            raise HTTPException(
                status_code=500,
                detail="ALLOWED_ORIGINS must be configured in production.",
            )
        if not clean:
            return False
        return clean in allowed

    if not clean:
        return True
    host = (request.headers.get("host") or "").split(":")[0].lower()
    req_netloc = (request.headers.get("host") or "").lower()
    parsed = urlsplit(clean)
    origin_netloc = parsed.netloc.lower()
    if origin_netloc and (origin_netloc == req_netloc or parsed.hostname == host):
        return True
    return clean in settings.parsed_allowed_origins


@app.on_event("startup")
def _validate_production_config():
    if settings.is_production:
        missing = []
        if not settings.parsed_allowed_origins:
            missing.append("ALLOWED_ORIGINS")
        if not settings.google_redirect_uri.strip():
            missing.append("GOOGLE_REDIRECT_URI")
        if missing:
            raise RuntimeError(
                f"Missing required production setting(s): {', '.join(missing)}"
            )


@app.middleware("http")
async def security_and_csrf_middleware(request: Request, call_next):
    # Verify CSRF double-submit + Origin on state-changing cookie requests
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        if settings.is_production and not settings.parsed_allowed_origins:
            return JSONResponse({"detail": "ALLOWED_ORIGINS must be configured in production."}, status_code=500)
        origin = request.headers.get("origin", "")
        if origin and not _is_trusted_origin(request, origin):
            return JSONResponse({"detail": "Cross-site origin blocked."}, status_code=403)
        referer = request.headers.get("referer", "")
        if not origin and referer:
            ref_parts = urlsplit(referer)
            ref_origin = f"{ref_parts.scheme}://{ref_parts.netloc}" if ref_parts.netloc else ""
            if ref_origin and not _is_trusted_origin(request, ref_origin):
                return JSONResponse({"detail": "Cross-site referer blocked."}, status_code=403)

        has_bearer = (request.headers.get("authorization") or "").lower().startswith("bearer ")
        has_cookie_auth = bool(request.cookies.get(SESSION_COOKIE_NAME))
        if has_cookie_auth or not has_bearer:
            cookie_csrf = request.cookies.get(CSRF_COOKIE_NAME) or ""
            header_csrf = request.headers.get("x-csrf-token") or ""
            if not cookie_csrf or not header_csrf or not hmac.compare_digest(cookie_csrf, header_csrf):
                return JSONResponse({"detail": "Invalid or missing CSRF token."}, status_code=403)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(self), geolocation=()"
    response.headers["Content-Security-Policy"] = _CSP_HEADER
    if is_https_request(request):
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


# One request_id per request, attached to every log line made while handling it
# (including the ones inside the graph's worker threads), and returned to the
# client in the X-Request-ID header so a bug report can be traced in the logs.
@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = (request.headers.get("X-Request-ID") or uuid.uuid4().hex)[:32]
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        raise
    response.headers["X-Request-ID"] = request_id
    path = request.url.path
    if path != "/health" and not path.startswith("/static"):
        metrics_log.info(
            "request",
            method=request.method,
            path=path,
            status=response.status_code,
            duration_ms=int((time.perf_counter() - started) * 1000),
            user_id=getattr(request.state, "user_id", None),
        )
    return response


# --- request/response schemas ---

class StartSessionResponse(BaseModel):
    thread_id: str


class ChatRequest(BaseModel):
    thread_id: str
    user_input: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    final_result: str
    classifier: str
    chips: list[str] = Field(default_factory=list)


class RenameSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


# --- helpers ---

def delete_threads_checkpoints_strict(thread_ids: list[str]) -> None:
    """Delete LangGraph checkpoints for all given thread_ids, even during server warm-up.

    Raises on failure so account/session deletion never reports false success.
    """
    clean_ids = [str(tid) for tid in thread_ids if tid]
    if not clean_ids:
        return

    if is_ready() and pr._saver is not None:
        for tid in clean_ids:
            pr._saver.delete_thread(tid)
        return

    import psycopg

    with psycopg.connect(settings.sync_database_url, autocommit=False) as conn:
        with conn.cursor() as cur:
            for tbl in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                cur.execute("SELECT to_regclass(%s)", (tbl,))
                if cur.fetchone()[0] is not None:
                    cur.execute(f"DELETE FROM {tbl} WHERE thread_id = ANY(%s)", (clean_ids,))
        conn.commit()


def drop_thread(thread_id: str):
    """Deletes the persisted graph state, including resume text, for a session.

    The SQLAlchemy Message rows are intentionally not deleted, so History can
    still display the old conversation after resume data is removed.
    """
    try:
        delete_threads_checkpoints_strict([thread_id])
    except Exception as e:
        logger.warning("Couldn't delete checkpoints for %s: %s", thread_id, e)


def cleanup_old_sessions():
    """Best-effort cleanup, run at most once an hour. A cleanup-query problem
    must not block new sessions."""
    global _last_purge
    if not is_ready():
        return
    if time.time() - _last_purge < PURGE_EVERY_SECONDS:
        return
    _last_purge = time.time()

    try:
        purged_threads = pr.purge_inactive_threads(SESSION_MAX_AGE_SECONDS)
        for thread_id in purged_threads:
            logger.info("Cleaned up expired session %s", thread_id)
    except Exception as e:
        # The checkpoint timestamp query depends on the installed LangGraph
        # checkpoint schema. Keep session creation working if that query needs
        # adjustment; verify the query separately before relying on cleanup.
        logger.warning("Automatic checkpoint cleanup skipped: %s", e)

    try:
        import recording_storage as rs

        purged_recordings = rs.cleanup_expired_recordings_sync()
        if purged_recordings:
            logger.info("Cleaned up %d expired video recordings", purged_recordings)
    except Exception as e:
        logger.warning("Automatic recording retention cleanup skipped: %s", e)


async def get_owned_session(db: AsyncSession, thread_id: str, user_sub: str) -> ChatSession:
    """Returns the session only if it belongs to this user (sub UUID), otherwise 404.
    Using 404 (not 403) means users can't probe for other people's session IDs."""
    try:
        sid = uuid.UUID(thread_id)
        uid = uuid.UUID(str(user_sub))
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found.")
    row = await db.scalar(
        select(ChatSession).where(ChatSession.id == sid, ChatSession.user_id == uid)
    )
    if not row:
        raise HTTPException(status_code=404, detail="Session not found.")
    return row


# --- frontend ---
# serves the chat UI at the root URL, and any other files placed in /static
app.mount("/static", StaticFiles(directory="static"), name="static")


def _render_legal_page(title: str, active_slug: str, body_html: str) -> HTMLResponse:
    """Render a public standalone legal page (Privacy Policy or Terms of Service)."""
    other_link = '<a href="/terms">Terms of Service</a>' if active_slug == "privacy" else '<a href="/privacy">Privacy Policy</a>'
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_escape(title)} — HireReady</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='16' fill='%235B8CFF'/%3E%3Ctext x='50%25' y='54%25' dominant-baseline='middle' text-anchor='middle' font-family='Inter,Arial,sans-serif' font-weight='800' font-size='28' fill='%230E1420'%3EHR%3C/text%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@6..72,500;6..72,600&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: #161B26;
    color: #EEF1F6;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    line-height: 1.65;
    font-size: 15.5px;
  }}
  a {{ color: #5B8CFF; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .wrap {{ max-width: 780px; margin: 0 auto; padding: 36px 24px 64px; }}
  .topbar {{
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding-bottom: 20px; border-bottom: 1px solid #2A3244; margin-bottom: 32px;
    flex-wrap: wrap;
  }}
  .brand {{
    display: inline-flex; align-items: center; gap: 10px;
    color: #EEF1F6; font-weight: 700; font-size: 17px;
  }}
  .brand-badge {{
    width: 30px; height: 30px; border-radius: 8px; background: #5B8CFF; color: #0E1420;
    display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 13px;
  }}
  .nav {{ display: flex; gap: 20px; font-size: 14px; }}
  .card {{
    background: #202735; border: 1px solid #2D3648; border-radius: 16px;
    padding: 32px 28px;
  }}
  h1 {{
    margin: 0 0 6px; font-family: 'Source Serif 4', Georgia, serif;
    font-size: 32px; line-height: 1.2; font-weight: 600;
  }}
  .updated {{ color: #9AA5B8; font-size: 13.5px; margin: 0 0 24px; }}
  h2 {{
    margin: 26px 0 8px; font-family: 'Source Serif 4', Georgia, serif;
    font-size: 20px; font-weight: 600; color: #EEF1F6;
  }}
  p, li {{ color: #C5CCDA; margin: 8px 0; }}
  ul, ol {{ padding-left: 20px; margin: 8px 0 12px; }}
  li {{ margin-bottom: 8px; }}
  strong {{ color: #EEF1F6; }}
  code {{
    background: #161B26; padding: 2px 6px; border-radius: 5px;
    font-size: 13.5px; color: #EEF1F6;
  }}
  @media (max-width: 600px) {{
    .card {{ padding: 22px 18px; }}
    h1 {{ font-size: 26px; }}
  }}
</style>
</head>
<body>
  <div class="wrap">
    <header class="topbar">
      <a href="/" class="brand">
        <span class="brand-badge">HR</span>
        <span>HireReady</span>
      </a>
      <nav class="nav">
        <a href="/">Home</a>
        {other_link}
      </nav>
    </header>
    <main class="card">
      {body_html}
    </main>
  </div>
</body>
</html>"""
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/privacy", response_class=HTMLResponse)
def privacy_page():
    body = """
      <h1>HireReady Privacy Policy</h1>
      <p class="updated">Last updated: December 24, 2026</p>
      <p>HireReady helps you practise job interviews. This page explains what data we collect, where it is stored, which outside services receive it, how long it is kept, and how you can delete it.</p>

      <h2>1. What we collect</h2>
      <ul>
        <li><strong>Account details:</strong> Your email address and display name (from sign-up, Google Sign-In, or Account settings). If you sign in with Google, we store your Google user ID (<code>sub</code>). If you sign up with a password, Neon Auth stores and checks your credentials.</li>
        <li><strong>Practice setup and resume:</strong> Your target company, target role, and the text extracted from your uploaded PDF resume (up to 5 MB and 25 pages). We delete the temporary PDF file right after reading its text.</li>
        <li><strong>Chats and coding practice:</strong> Your chat messages, feedback, and selected DSA topics and difficulty levels.</li>
        <li><strong>Mock interviews, scores, and camera checks:</strong> Interview questions, spoken or typed answers (transcripts), speaking metrics (pace, filler words, pauses), scores, and browser focus events (face missing, multiple faces, or switching tabs or windows for more than 3 seconds). Face detection runs inside your browser — video frames are not uploaded or saved unless you turn <strong>Record</strong> ON.</li>
        <li><strong>Optional video recordings:</strong> Saved only when you turn <strong>Record</strong> ON and accept consent before the interview (up to 25 MB per video). This saves your camera video and microphone audio for playback in <strong>Records</strong>.</li>
        <li><strong>Login cookies:</strong> Essential security cookies (<code>hr_session</code> to keep you signed in and <code>hr_csrf</code> to protect forms). No tracking or ad cookies.</li>
      </ul>

      <h2>2. Where your data is stored</h2>
      <ul>
        <li><strong>Render:</strong> Hosts the HireReady web server. Your requests, chats, and file uploads pass through Render.</li>
        <li><strong>Neon PostgreSQL:</strong> Stores your account details, chats, extracted resume checkpoints, interview scores, browser focus events, and optional saved video recordings (max 25 MB each).</li>
        <li><strong>Redis / server memory:</strong> Rate-limit counters and logged-out session IDs are kept temporarily in Redis (when configured on Render) or in server memory until their timer expires.</li>
        <li><strong>Database backups:</strong> Snapshots and backup branches in Neon can keep copies of deleted data until those backups expire or are removed.</li>
      </ul>

      <h2>3. Outside services that receive your data</h2>
      <ul>
        <li><strong>Google OAuth:</strong> If you choose <em>Continue with Google</em>, Google handles sign-in and shares your verified email, name, and Google user ID (<code>sub</code>).</li>
        <li><strong>Neon Auth:</strong> Handles email and password sign-up and sign-in.</li>
        <li><strong>Groq:</strong> Receives your prompts, resume text context, and interview answers. For voice answers, your browser records your microphone audio and sends it to Render, then Groq (Whisper) transcribes it (we do not use browser speech recognition APIs).</li>
        <li><strong>Tavily:</strong> Receives company and role search queries when researching a company's interview process.</li>
        <li><strong>Microsoft Edge Text-to-Speech (<code>edge-tts</code>):</strong> Receives interviewer question text to generate spoken audio.</li>
        <li><strong>Google Fonts (<code>fonts.googleapis.com</code>, <code>fonts.gstatic.com</code>):</strong> Your browser downloads fonts from Google, which sends your IP address and standard browser headers to Google.</li>
        <li><strong>jsDelivr (<code>cdn.jsdelivr.net</code>) and Google Cloud Storage (<code>storage.googleapis.com</code>):</strong> Your browser downloads the 3D library (Three.js) from jsDelivr and face detection files (MediaPipe) from jsDelivr and Google Cloud Storage, which sends your IP address and browser headers when loading them.</li>
      </ul>

      <h2>4. How long we keep it</h2>
      <ul>
        <li><strong>Inactive AI checkpoints and resume text (7 days):</strong> When a chat has no activity for 7 days, HireReady automatically deletes its AI working checkpoint (which holds the extracted resume text for that chat). Past chat messages stay readable in History, but new AI replies in that chat are disabled.</li>
        <li><strong>Login cookies (<code>hr_session</code>):</strong> Expire after 7 days, or right away when you click <strong>Log out</strong>.</li>
        <li><strong>Saved video recordings (30 days):</strong> Stored in Neon PostgreSQL and automatically deleted 30 days after recording (or sooner if you delete a video or delete your account). Because database space on our free tier is limited, download any video you want to keep before it expires.</li>
        <li><strong>Account, chats, and scores:</strong> Kept in Neon PostgreSQL until you delete them (plus temporary retention in Neon database backups until those backups expire).</li>
      </ul>

      <h2>5. How you can delete your data</h2>
      <ul>
        <li><strong>Resume in a chat:</strong> Click <strong>Delete → Resume</strong> inside that chat.</li>
        <li><strong>A chat:</strong> Click <strong>Delete → Chat</strong> or the delete icon in the sidebar.</li>
        <li><strong>A saved video:</strong> Open <strong>Records</strong> and click <strong>Delete</strong> on that video.</li>
        <li><strong>Your whole account:</strong> Open <strong>Account settings → Delete account</strong>. This deletes your HireReady user record, login sessions, chats, messages, scores, saved videos, AI checkpoints (including during server warm-up), and Neon Auth login record. If any part of deletion fails, HireReady shows an error instead of reporting success.</li>
      </ul>

      <h2>6. Contact</h2>
      <p>Questions or deletion requests? Email <a href="mailto:solankikrishn965@gmail.com">solankikrishn965@gmail.com</a>.</p>
    """
    return _render_legal_page("Privacy Policy", "privacy", body)


@app.get("/terms", response_class=HTMLResponse)
def terms_page():
    body = """
      <h1>HireReady Terms of Service</h1>
      <p class="updated">Last updated: December 24, 2026</p>
      <p>By using HireReady, you agree to these short terms:</p>
      <ol>
        <li><strong>Practice tool only:</strong> HireReady provides AI-generated interview coaching, coding practice, and feedback. We do not guarantee accuracy, job offers, or interview results. Always review AI code and advice yourself.</li>
        <li><strong>Your account and content:</strong> Keep your sign-in details safe. You keep ownership of your resume, answers, and recordings, and give HireReady permission to send them to the services listed in our <a href="/privacy">Privacy Policy</a> strictly to run your practice sessions. Only upload content you have the right to share.</li>
        <li><strong>Fair usage limits:</strong> To keep HireReady free and reliable, limits apply (up to 150 chat messages per day, 10 messages per minute, 10 new sessions per hour, 20 video uploads per hour, plus sign-in and voice limits). Do not abuse, scrape, or overload the service.</li>
        <li><strong>Availability:</strong> HireReady is provided as is. Features and daily limits may change, pause, or stop at any time.</li>
        <li><strong>Account removal:</strong> You can delete your account anytime in <strong>Account settings</strong>. We may suspend accounts that abuse the service or try to bypass limits.</li>
        <li><strong>Contact:</strong> Questions about these terms? Email <a href="mailto:solankikrishn965@gmail.com">solankikrishn965@gmail.com</a>.</li>
      </ol>
    """
    return _render_legal_page("Terms of Service", "terms", body)


@app.get("/")
def serve_frontend(request: Request):
    resp = FileResponse("static/index.html", headers={"Cache-Control": "no-store"})
    if not request.cookies.get(CSRF_COOKIE_NAME):
        resp.set_cookie(
            key=CSRF_COOKIE_NAME,
            value=generate_csrf_token(),
            max_age=7 * 24 * 60 * 60,
            httponly=False,
            secure=is_https_request(request),
            samesite="lax",
            path="/",
        )
    return resp


# --- endpoints ---

@app.get("/health")
def health_check():
    """Confirms the server is up. 'ready' turns true once the AI engine has loaded."""
    return {"status": "ok", "ready": is_ready()}


def _require_admin_secret(request: Request) -> None:
    expected = settings.admin_secret.strip()
    if not expected:
        raise HTTPException(status_code=404, detail="Not found.")
    provided = request.headers.get("x-admin-secret", "").strip()
    if not provided:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            provided = auth.split(" ", 1)[1].strip()
    if not provided or not hmac.compare_digest(expected, provided):
        raise HTTPException(status_code=403, detail="Forbidden.")


@app.get("/admin/users")
async def get_admin_users(
    request: Request,
    format: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Returns per-user session metrics (requires ADMIN_SECRET header)."""
    _require_admin_secret(request)
    stmt = (
        select(User)
        .options(selectinload(User.sessions).selectinload(ChatSession.messages))
        .order_by(User.created_at.desc())
    )
    res = await db.execute(stmt)
    users = res.scalars().all()

    user_data = []
    total_sessions_count = 0
    total_messages_count = 0
    company_counts = {}

    for u in users:
        u_sessions = u.sessions or []
        total_sessions_count += len(u_sessions)
        u_messages = [m for s in u_sessions for m in (s.messages or [])]
        total_messages_count += len(u_messages)

        all_dates = [s.created_at for s in u_sessions if s.created_at] + [
            m.created_at for m in u_messages if m.created_at
        ]
        last_active = (
            max(all_dates).strftime("%Y-%m-%d %H:%M")
            if all_dates
            else (u.created_at.strftime("%Y-%m-%d %H:%M") if u.created_at else "Never")
        )

        agent_breakdown = {}
        for m in u_messages:
            if m.agent_used:
                agent_breakdown[m.agent_used] = agent_breakdown.get(m.agent_used, 0) + 1

        session_list = []
        for s in u_sessions:
            s_msgs = s.messages or []
            session_list.append({
                "title": s.title,
                "date": s.created_at.strftime("%Y-%m-%d %H:%M") if s.created_at else "-",
                "messages": len(s_msgs),
            })
            if "@" in s.title:
                comp = s.title.split("@")[-1].strip()
                company_counts[comp] = company_counts.get(comp, 0) + 1

        user_data.append({
            "email": u.email,
            "joined": u.created_at.strftime("%Y-%m-%d %H:%M") if u.created_at else "-",
            "session_count": len(u_sessions),
            "message_count": len(u_messages),
            "last_active": last_active,
            "agent_breakdown": agent_breakdown,
            "sessions": session_list,
        })

    data = {
        "total_users": len(users),
        "total_sessions": total_sessions_count,
        "total_messages": total_messages_count,
        "active_users": sum(1 for u in user_data if u["session_count"] > 0),
        "top_companies": dict(sorted(company_counts.items(), key=lambda x: x[1], reverse=True)[:10]),
        "users": user_data,
    }

    accept_header = request.headers.get("accept", "")
    if format == "json" or "application/json" in accept_header:
        return data

    rows_html = ""
    for u in user_data:
        sessions_badges = "".join(
            f'<div class="session-pill"><strong>{html_escape(str(s["title"]))}</strong> <span class="badge-count">({s["messages"]} msgs)</span></div>'
            for s in u["sessions"]
        ) or '<span style="color:#71717a; font-size:12px;">No sessions started yet</span>'

        agents_str = html_escape(", ".join(f"{k.upper()}: {v}" for k, v in u["agent_breakdown"].items()) or "-")

        rows_html += f"""
        <tr>
          <td><strong style="color:#ffffff;">{html_escape(str(u["email"]))}</strong></td>
          <td style="color:#a1a1aa; font-size:12.5px;">{html_escape(str(u["joined"]))}</td>
          <td><span class="count-pill">{u["session_count"]}</span></td>
          <td><span class="count-pill">{u["message_count"]}</span></td>
          <td style="color:#a1a1aa; font-size:12px;">{html_escape(str(u["last_active"]))}</td>
          <td style="color:#a1a1aa; font-size:12px;">{agents_str}</td>
          <td><div class="session-pills-wrap">{sessions_badges}</div></td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HireReady — User Analytics</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0d0d0d;
    color: #f4f4f5;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    padding: 32px 24px;
    line-height: 1.5;
  }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  .header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 28px; padding-bottom: 20px; border-bottom: 1px solid #27272a; }}
  .header h1 {{ font-size: 22px; font-weight: 700; color: #ffffff; display: flex; align-items: center; gap: 10px; }}
  .header a {{ color: #a1a1aa; font-size: 13px; text-decoration: none; padding: 6px 12px; border: 1px solid #3f3f46; border-radius: 6px; transition: background 0.15s, color 0.15s; }}
  .header a:hover {{ background: #27272a; color: #ffffff; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 32px; }}
  .stat-card {{ background: #18181b; border: 1px solid #27272a; border-radius: 10px; padding: 18px 20px; }}
  .stat-card .label {{ font-size: 11.5px; font-weight: 600; text-transform: uppercase; color: #a1a1aa; letter-spacing: 0.05em; margin-bottom: 6px; }}
  .stat-card .value {{ font-size: 28px; font-weight: 700; color: #ffffff; }}
  .table-card {{ background: #18181b; border: 1px solid #27272a; border-radius: 12px; overflow: hidden; }}
  .table-title {{ padding: 16px 20px; font-size: 15px; font-weight: 600; border-bottom: 1px solid #27272a; display: flex; justify-content: space-between; align-items: center; }}
  table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 13.5px; }}
  th {{ background: #202024; color: #a1a1aa; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; padding: 12px 18px; border-bottom: 1px solid #27272a; font-weight: 600; }}
  td {{ padding: 14px 18px; border-bottom: 1px solid #27272a; vertical-align: top; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #1c1c20; }}
  .count-pill {{ background: #27272a; border: 1px solid #3f3f46; color: #ffffff; font-weight: 600; font-size: 12px; padding: 3px 8px; border-radius: 12px; display: inline-block; }}
  .session-pills-wrap {{ display: flex; flex-direction: column; gap: 4px; max-width: 320px; }}
  .session-pill {{ font-size: 12px; color: #e4e4e7; background: #27272a; border: 1px solid #3f3f46; border-radius: 6px; padding: 4px 8px; line-height: 1.3; }}
  .badge-count {{ color: #a1a1aa; font-weight: 400; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1><span>📊</span> HireReady — User Analytics</h1>
    <div>
      <a href="/admin/users?format=json" target="_blank">View Raw JSON</a>
    </div>
  </div>

  <div class="stats-grid">
    <div class="stat-card">
      <div class="label">Total Registered</div>
      <div class="value">{data["total_users"]}</div>
    </div>
    <div class="stat-card">
      <div class="label">Total Sessions</div>
      <div class="value">{data["total_sessions"]}</div>
    </div>
    <div class="stat-card">
      <div class="label">Total Messages Exchanged</div>
      <div class="value">{data["total_messages"]}</div>
    </div>
    <div class="stat-card">
      <div class="label">Active Users</div>
      <div class="value">{data["active_users"]}</div>
    </div>
  </div>

  <div class="table-card">
    <div class="table-title">
      <span>User Breakdown ({data["total_users"]} accounts)</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>User Email</th>
          <th>Joined</th>
          <th>Sessions</th>
          <th>Messages</th>
          <th>Last Active</th>
          <th>Agent Breakdown</th>
          <th>Target Companies & Roles</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    return HTMLResponse(content=html)


async def _find_latest_saved_resume(
    db: AsyncSession, user_id: uuid.UUID
) -> tuple[str | None, str | None]:
    """Return (resume_text, session_title) from the user's latest session checkpoint that still has one."""
    if not is_ready():
        return None, None
    rows = list(
        await db.scalars(
            select(ChatSession)
            .where(ChatSession.user_id == user_id)
            .order_by(ChatSession.created_at.desc())
            .limit(10)
        )
    )
    for row in rows:
        try:
            snapshot = await asyncio.to_thread(
                compiled_graph.get_state,
                {"configurable": {"thread_id": str(row.id)}},
            )
            txt = (snapshot.values or {}).get("resume_text") if snapshot else None
            if isinstance(txt, str) and txt.strip():
                return txt, row.title
        except Exception:
            continue
    return None, None


@app.get("/resume/saved")
async def get_saved_resume_status(
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    """Report whether this user already has a saved resume text available for reuse."""
    uid = uuid.UUID(str(user["sub"]))
    saved_text, source_title = await _find_latest_saved_resume(db, uid)
    return {
        "has_saved_resume": bool(saved_text),
        "source_title": source_title,
    }


@app.post("/session", response_model=StartSessionResponse)
async def start_session(
    company_name: str = Form(..., max_length=120),
    role: str = Form(..., max_length=120),
    resume: UploadFile | None = File(default=None),
    user: dict = Depends(session_per_hour),
    db: AsyncSession = Depends(get_db),
):
    """Creates a new conversation session for the logged-in user.
       Call this ONCE at the start of a conversation."""

    require_ready()

    company_name = company_name.strip()
    role = role.strip()
    if not company_name or not role:
        raise HTTPException(status_code=400, detail="Company and role are required.")
    if len(company_name) > 120 or len(role) > 120:
        raise HTTPException(status_code=400, detail="Company and role must be 120 characters or less.")

    await asyncio.to_thread(cleanup_old_sessions)

    uid = uuid.UUID(str(user["sub"]))
    data = b""
    has_uploaded_file = resume is not None and bool((resume.filename or "").strip())
    if has_uploaded_file and resume is not None:
        orig_name = (resume.filename or "").lower()
        if orig_name and not orig_name.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Resume must be a .pdf file.")

        # Read one byte past the limit, so oversized files are rejected without
        # loading the whole thing into memory.
        data = await resume.read(MAX_RESUME_BYTES + 1)
        if len(data) > MAX_RESUME_BYTES:
            raise HTTPException(status_code=413, detail="Resume is too large (max 5 MB).")
        if not data.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Please upload a valid PDF file.")

        try:
            pdf_reader = PdfReader(io.BytesIO(data))
            if len(pdf_reader.pages) < 1 or len(pdf_reader.pages) > 25:
                raise HTTPException(status_code=400, detail="Resume PDF must contain 1 to 25 pages.")
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=400, detail="Could not read PDF file. Please upload a valid PDF.")

    thread_id = str(uuid.uuid4())

    if has_uploaded_file:
        tmp_path = None
        try:
            # Always write with a server-generated UUID path (never client filename)
            with tempfile.NamedTemporaryFile(prefix=f"{thread_id}_", suffix=".pdf", delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name

            # Extract the PDF text. The PDF file itself is temporary; the extracted
            # text is saved in the LangGraph PostgreSQL checkpoint below.
            resume_text = await asyncio.to_thread(pr.extract_resume_text, tmp_path)
        except ValueError as e:
            logger.error("Resume has no readable text: %s", e)
            raise HTTPException(
                status_code=400,
                detail="Couldn't read text from that PDF. Make sure it isn't a scanned image.",
            )
        except Exception as e:
            logger.exception("Resume processing failed: %s", e)
            raise HTTPException(
                status_code=500,
                detail="Couldn't process your resume. Please try again.",
            )
        finally:
            # The uploaded PDF itself is never kept on disk.
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
    else:
        resume_text, _ = await _find_latest_saved_resume(db, uid)
        if not resume_text:
            raise HTTPException(status_code=400, detail="Please upload your resume PDF (max 5 MB).")

    try:
        # Seed the new thread's initial state without running any graph nodes.
        config = {"configurable": {"thread_id": thread_id}}
        await asyncio.to_thread(
            compiled_graph.update_state,
            config,
            {
                "company_name": company_name,
                "role": role,
                "user_input": "",
                "messages": [],
                "classifier": "",
                "difficulty_level": "",
                "topic": "",
                "requested_topics": [],
                "final_result": "",
                "candidate_questions": {},
                "resume_text": resume_text,
            },
        )
    except Exception as e:
        logger.error("Couldn't create session state: %s", e)
        await asyncio.to_thread(drop_thread, thread_id)
        raise HTTPException(status_code=500, detail="Couldn't start the session. Please try again.")

    # Only create the DB row after everything else succeeded, so failures leave no orphan rows
    try:
        user_id = await ensure_user_record(db, user)
        db.add(
            ChatSession(
                id=uuid.UUID(thread_id),
                user_id=user_id,
                title=f"{role} @ {company_name}"[:200],
            )
        )
        await db.commit()
    except Exception as e:
        logger.error("Couldn't save session row: %s", e)
        await db.rollback()
        await asyncio.to_thread(drop_thread, thread_id)
        raise HTTPException(status_code=500, detail="Couldn't start the session. Please try again.")

    return StartSessionResponse(thread_id=thread_id)


@app.delete("/session/{thread_id}")
async def end_session(
    thread_id: str,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    """Deletes persisted resume/graph state. The separate DB chat history is kept."""
    await get_owned_session(db, thread_id, user["sub"])
    require_ready()
    await asyncio.to_thread(drop_thread, thread_id)
    return {"status": "ok"}


@app.patch("/sessions/{thread_id}")
async def rename_session(
    thread_id: str,
    payload: RenameSessionRequest,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    """Renames an owned chat session."""
    clean_title = payload.title.strip()
    if not clean_title:
        raise HTTPException(status_code=400, detail="Chat name cannot be empty.")
    session_row = await get_owned_session(db, thread_id, user["sub"])
    session_row.title = clean_title[:200]
    await db.commit()
    return {"id": str(session_row.id), "title": session_row.title}


@app.delete("/sessions/{thread_id}")
async def delete_session(
    thread_id: str,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    """Deletes the chat session, all of its messages, and any checkpoint/resume data."""
    session_row = await get_owned_session(db, thread_id, user["sub"])
    require_ready()
    session_id = session_row.id
    await asyncio.to_thread(drop_thread, thread_id)
    await db.execute(delete(Message).where(Message.session_id == session_id))
    await db.execute(delete(ChatSession).where(ChatSession.id == session_id))
    await db.commit()
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(global_ai_per_day), Depends(chat_per_day)])
async def chat(
    payload: ChatRequest,
    user: dict = Depends(chat_per_minute),
    db: AsyncSession = Depends(get_db),
):
    """Sends one user message into one of the caller's sessions and returns the answer."""

    require_ready()

    user_text = payload.user_input.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    session_row = await get_owned_session(db, payload.thread_id, user["sub"])
    session_id = session_row.id
    # Release the DB connection now, so it isn't held open during the slow LLM call
    await db.rollback()

    # Resume text is stored in the PostgreSQL checkpoint, so it survives API
    # restarts. If the checkpoint was deliberately deleted, Continue is unavailable.
    config = {"configurable": {"thread_id": payload.thread_id}}
    try:
        snapshot = await asyncio.to_thread(compiled_graph.get_state, config)
    except Exception as e:
        logger.error("Couldn't load session state for %s: %s", payload.thread_id, e)
        raise HTTPException(
            status_code=500,
            detail="Couldn't load this session. Please try again.",
        )
    if not snapshot or not snapshot.values or not snapshot.values.get("resume_text"):
        raise HTTPException(
            status_code=404,
            detail="Resume data is unavailable for this session. Start a new session and upload your resume again.",
        )

    # Collects token usage from every LLM call the graph makes for this request.
    # Imported here because langchain is loaded in the background at startup.
    from langchain_core.callbacks import UsageMetadataCallbackHandler
    usage_cb = UsageMetadataCallbackHandler()
    run_config = {**config, "callbacks": [usage_cb]}

    started = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            compiled_graph.invoke, {"user_input": user_text}, config=run_config
        )
    except pr.RateLimitExceeded as e:
        # 503 tells the frontend this is transient and worth retrying shortly.
        logger.error("Rate limit exhausted for thread %s: %s", payload.thread_id, e)
        raise HTTPException(
            status_code=503,
            detail="The AI provider is rate-limiting requests right now. Please wait a few seconds and click Retry.",
            headers={"Retry-After": "15"},
        )
    except Exception as e:
        logger.exception("chat() failed for thread %s: %s", payload.thread_id, e)
        raise HTTPException(
            status_code=500,
            detail="Something went wrong while generating the answer. Please try again.",
        )
    latency_ms = int((time.perf_counter() - started) * 1000)

    usage = usage_cb.usage_metadata or {}
    tokens_in = sum(u.get("input_tokens", 0) for u in usage.values()) if usage else None
    tokens_out = sum(u.get("output_tokens", 0) for u in usage.values()) if usage else None
    metrics_log.info(
        "chat_completed",
        thread_id=payload.thread_id,
        agent=result["classifier"],
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )

    # Saving history must never break a chat the user already got an answer for
    try:
        db.add_all([
            Message(session_id=session_id, role="user", content=user_text),
            Message(
                session_id=session_id,
                role="assistant",
                content=result["final_result"],
                agent_used=result["classifier"],
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            ),
        ])
        await db.commit()
    except Exception as e:
        logger.error("Couldn't save messages for %s: %s", payload.thread_id, e)
        await db.rollback()

    return ChatResponse(
        final_result=result["final_result"],
        classifier=result["classifier"],
        chips=list(result.get("chips") or []),
    )


# --- history endpoints (base for the future progress dashboard) ---

@app.get("/sessions")
async def list_sessions(
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = uuid.UUID(str(user["sub"]))
    rows = await db.scalars(
        select(ChatSession)
        .where(ChatSession.user_id == uid)
        .order_by(ChatSession.created_at.desc())
    )
    return [{"id": str(s.id), "title": s.title, "created_at": s.created_at} for s in rows]


@app.get("/sessions/{thread_id}/status")
async def session_status(
    thread_id: str,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    """Reports whether this owned session still has resume/checkpoint data."""
    await get_owned_session(db, thread_id, user["sub"])
    require_ready()
    config = {"configurable": {"thread_id": thread_id}}
    try:
        snapshot = await asyncio.to_thread(compiled_graph.get_state, config)
        can_continue = bool(snapshot and snapshot.values and snapshot.values.get("resume_text"))
    except Exception as e:
        logger.warning("Couldn't inspect checkpoint for %s: %s", thread_id, e)
        can_continue = False
    return {"can_continue": can_continue}


@app.get("/sessions/{thread_id}/messages")
async def session_messages(
    thread_id: str,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    s = await get_owned_session(db, thread_id, user["sub"])
    rows = await db.scalars(
        select(Message).where(Message.session_id == s.id).order_by(Message.created_at)
    )
    return [
        {"role": m.role, "content": m.content, "agent": m.agent_used, "latency_ms": m.latency_ms}
        for m in rows
    ]


if __name__ == "__main__":
    import uvicorn
    # Keep a single worker so this process owns one shared graph/checkpointer pool.
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug and not settings.is_production,
    )