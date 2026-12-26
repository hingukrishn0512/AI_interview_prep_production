# HireReady

AI interview preparation platform built with **FastAPI**, **LangGraph**, **Neon PostgreSQL**, **Neon Auth**, **Google OAuth 2.0 (PKCE)**, **Groq**, and **Tavily**, served as a single Render web service (`https://ai-interview-prep-production.onrender.com`).

---

## Core Features

- **Authentication & Privacy**
  - Email/password sign-up and sign-in via **Neon Auth** with OTP email verification and OTP password reset.
  - **Continue with Google** via OAuth 2.0 Authorization Code + PKCE (`state` + `code_verifier`), verified server-side and keyed by `sub` with password-confirmed account linking.
  - Signed `HttpOnly`, `SameSite=Lax`, `Secure` (HTTPS) session cookies (`hr_session`) plus double-submit CSRF protection (`hr_csrf`).
  - Public `/privacy` and `/terms` pages, explicit consent before camera/mic recording, and complete account/data deletion (`DELETE /auth/account`).

- **Coach Chat (`POST /chat/stream` & `POST /chat`)**
  - Grounded on the candidate's uploaded PDF resume (up to 5 MB / 25 pages) and optional pasted Job Description.
  - Real-time chunked Server-Sent Events (SSE) responses with a live `Thinking...` timer.
  - Routes prompts across specialized nodes: **DSA**, **Behavioral (STAR)**, **Company Research (Tavily)**, **Resume / JD Gap**, and **General Interview Coach** (including **System Design**, **ML / GenAI**, and **SQL** practice).
  - Step-by-step clickable DSA chips, LeetCode & AI-generated problems, spaced-repetition tracking (`DsaProgress`) with `"Recommended for you"` picks, split code editor, in-browser **Pyodide** Python test runner, and 👍/👎 reply feedback (`POST /messages/{id}/feedback`).

- **3D Mock Interview & Progress Tracking**
  - Interactive 3D interviewer (`Three.js`) with **Edge-TTS** voice questions, **Groq Whisper** speech-to-text, and in-browser **MediaPipe** camera coaching (eye contact, head posture, camera framing, and tab-focus checks).
  - Structured evaluation across **correctness**, **confidence**, and **communication**, with print/PDF scorecard export, Home score-over-time SVG trend chart, and practice streak counter.
  - Optional WebM recording (max 25 MB) stored in Neon PostgreSQL with automatic **30-day retention** cleanup.

- **Reliability & Evals**
  - Per-user, per-IP, and site-wide daily AI rate caps (`ratelimit.py`) backed by Redis or in-memory fallback, plus exponential-backoff retries on transient provider `429` limits.
  - Automated unit/integration tests (`tests/test_*.py`), router evaluation (`eval_router.py`), and LLM scoring benchmark suite (`evals/`, `tests/test_scoring_eval_suite.py`).

---

## Local Development

### 1. Clone & Install

```bash
git clone https://github.com/hingukrishn0512/AI_interview_prep_production.git
cd AI_interview_prep_production
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and fill in your credentials (`GROQ_API_KEY`, `TAVILY_API_KEY`, `DATABASE_URL`, `NEON_AUTH_URL`, `APP_SECRET_KEY`, `ADMIN_SECRET`, and optional `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` / `REDIS_URL`).

### 3. Run Migrations & Server

```bash
alembic upgrade head
uvicorn main:app --reload --port 8000
```

Open `http://localhost:8000`.

### 4. Run Tests

```bash
python -m compileall -q .
# PowerShell:
Get-ChildItem tests\test_*.py | ForEach-Object { python $_.FullName }
```
