import asyncio
import base64
import json
import logging
import os
import random
import re
from typing import Any

import edge_tts
from groq import Groq

logger = logging.getLogger("interview_coach.interview")

INTERVIEW_LLM_MODEL = os.getenv("INTERVIEW_LLM_MODEL", "openai/gpt-oss-120b")
FAST_LLM_MODEL = os.getenv("INTERVIEW_FAST_LLM_MODEL", "llama-3.1-8b-instant")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo")
DEFAULT_TTS_VOICE = os.getenv("INTERVIEW_TTS_VOICE", "en-US-AndrewNeural")

FILLER_PATTERNS = [
    r"\bum+\b",
    r"\buh+\b",
    r"\berm+\b",
    r"\bhmm+\b",
    r"\bbasically\b",
    r"\bactually\b",
    r"\bliterally\b",
    r"\byou know\b",
    r"\bi mean\b",
    r"\bsort of\b",
    r"\bkind of\b",
    r"\blike\b",
]
_FILLER_RE = re.compile("|".join(FILLER_PATTERNS), re.IGNORECASE)


def _get_groq_client() -> Groq:
    return Groq(timeout=35.0, max_retries=2)


def _safe_score(val: Any, default: int | None = None) -> int | None:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return max(0, min(100, int(round(val))))
    m = re.search(r"-?\d+(?:\.\d+)?", str(val))
    if not m:
        return default
    return max(0, min(100, int(round(float(m.group(0))))))


def _extract_json(raw: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    text = match.group(0) if match else raw
    return json.loads(text)


def _chat_completion(prompt: str, temperature: float = 0.35, model: str | None = None) -> str:
    client = _get_groq_client()
    chosen = model or INTERVIEW_LLM_MODEL
    try:
        resp = client.chat.completions.create(
            model=chosen,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        if chosen != INTERVIEW_LLM_MODEL:
            resp = client.chat.completions.create(
                model=INTERVIEW_LLM_MODEL,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return (resp.choices[0].message.content or "").strip()
        raise


async def synthesize_speech(text: str, voice: str = DEFAULT_TTS_VOICE) -> bytes:
    """Synthesize natural spoken audio (MP3) using Edge neural TTS."""
    cleaned = re.sub(r"[`*_#>\[\]]", "", text).strip()
    if not cleaned:
        return b""
    communicate = edge_tts.Communicate(cleaned[:1500], voice)
    chunks: list[bytes] = []
    async for msg in communicate.stream():
        if msg.get("type") == "audio" and msg.get("data"):
            chunks.append(msg["data"])
    return b"".join(chunks)


async def synthesize_speech_b64(text: str, timeout_sec: float = 6.0) -> str | None:
    """Best-effort base64 MP3 synthesis for inline API responses."""
    try:
        audio = await asyncio.wait_for(synthesize_speech(text), timeout=timeout_sec)
        return base64.b64encode(audio).decode("ascii") if audio else None
    except Exception as e:
        logger.warning("Inline TTS skipped: %s", e)
        return None


def transcribe_audio(audio_bytes: bytes, filename: str = "answer.webm") -> dict[str, Any]:
    """Transcribe candidate speech with Groq Whisper and return text, segments, duration."""
    client = _get_groq_client()
    try:
        resp = client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=WHISPER_MODEL,
            response_format="verbose_json",
            language="en",
        )
    except Exception as e:
        logger.warning("Whisper verbose_json failed (%s), retrying plain json", e)
        resp = client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=WHISPER_MODEL,
            response_format="json",
            language="en",
        )

    if isinstance(resp, dict):
        data = resp
    elif hasattr(resp, "model_dump"):
        data = resp.model_dump()
    else:
        data = {
            "text": getattr(resp, "text", ""),
            "segments": getattr(resp, "segments", []) or [],
            "duration": getattr(resp, "duration", None),
        }

    return {
        "text": (data.get("text") or "").strip(),
        "segments": data.get("segments") or [],
        "duration": data.get("duration"),
    }


def analyze_speech_delivery(
    transcript: str,
    segments: list[dict[str, Any]] | None,
    duration_sec: float | None,
    audio_stability: int | None = None,
) -> dict[str, Any]:
    """Compute objective speaking pace, filler words, hesitation pauses, and confidence."""
    words = re.findall(r"[A-Za-z0-9']+", transcript or "")
    word_count = len(words)

    effective_duration = duration_sec if duration_sec and duration_sec > 0.5 else None
    if effective_duration is None and segments:
        last_end = max((float(s.get("end", 0) or 0) for s in segments), default=0.0)
        if last_end > 0.5:
            effective_duration = last_end

    wpm = int(round((word_count / effective_duration) * 60)) if effective_duration else 0
    wpm = max(0, min(wpm, 320))

    fillers = _FILLER_RE.findall(transcript or "")
    filler_count = len(fillers)

    pause_count = 0
    if segments and len(segments) > 1:
        prev_end = float(segments[0].get("end", 0) or 0)
        for seg in segments[1:]:
            start = float(seg.get("start", prev_end) or prev_end)
            if start - prev_end >= 1.5:
                pause_count += 1
            prev_end = max(prev_end, float(seg.get("end", start) or start))

    if word_count < 6:
        confidence_score = 30 if word_count > 0 else 0
        communication_score = 35 if word_count > 0 else 0
    else:
        # Pacing score: ideal conversational interview pace is 110-165 WPM.
        if wpm == 0:
            pace_score = 72
        elif 110 <= wpm <= 165:
            pace_score = 95
        elif 90 <= wpm < 110 or 165 < wpm <= 185:
            pace_score = 80
        elif 70 <= wpm < 90 or 185 < wpm <= 210:
            pace_score = 65
        else:
            pace_score = 50

        filler_ratio = (filler_count / max(word_count, 1)) * 100
        filler_penalty = min(int(round(filler_ratio * 4.5)), 35)
        pause_penalty = min(pause_count * 6, 25)
        length_bonus = 5 if word_count >= 35 else 0

        raw_conf = pace_score - filler_penalty - pause_penalty + length_bonus
        if audio_stability is not None:
            clamped_stab = max(0, min(int(audio_stability), 100))
            raw_conf = int(round(0.75 * raw_conf + 0.25 * clamped_stab))

        confidence_score = max(15, min(100, raw_conf))
        communication_score = max(
            20,
            min(100, int(round(92 - filler_penalty * 0.9 - pause_penalty * 0.6 + length_bonus))),
        )

    return {
        "word_count": word_count,
        "duration_sec": round(effective_duration, 1) if effective_duration else None,
        "wpm": wpm,
        "filler_count": filler_count,
        "pause_count": pause_count,
        "audio_stability": audio_stability,
        "confidence_score": confidence_score,
        "communication_score": communication_score,
    }


def extract_resume_projects(resume_text: str) -> list[str]:
    """Extract ordered project titles from the candidate's resume text."""
    text = (resume_text or "").strip()
    if not text:
        return []

    prompt = f"""Extract the exact list of projects from the resume below, in the exact order
they appear. Return ONLY a JSON object with a single key "projects" containing an array
of short project title strings (e.g. {{"projects": ["Project A", "Project B"]}}).
If no projects section or projects exist, return {{"projects": []}}. Do not invent titles.

Resume:
\"\"\"{text[:5000]}\"\"\""""
    try:
        raw = _chat_completion(prompt, temperature=0.0, model=FAST_LLM_MODEL)
        parsed = _extract_json(raw)
        items = parsed.get("projects") or []
        return [str(p).strip() for p in items if str(p).strip()][:8]
    except Exception as e:
        logger.warning("Could not extract resume projects: %s", e)
        return []


_OPENING_STYLES = [
    "warm, encouraging, and conversational",
    "crisp, upbeat, and structured",
    "friendly and curious about their journey",
    "calm, welcoming, and direct",
]

_PROBE_ANGLES = [
    "system architecture, data flow, and why they chose those tools",
    "debugging, failure handling, and tricky edge cases",
    "maintainability, testing, deployment, and monitoring",
    "scalability, latency bottlenecks, and real-world trade-offs",
    "user impact, measurable results, and what they would redesign today",
]


_DIFFICULTY_GUIDANCE = {
    "easy": "Beginner / Entry-level calibration: keep questions approachable and foundational, focus on core understanding and basic project flow, and grade encouragingly.",
    "medium": "Intermediate / Mid-level calibration: probe end-to-end architecture, practical trade-offs, testing/maintenance, and measurable impact with standard industry rigor.",
    "hard": "Senior / Hard calibration: challenge assumptions deeply on scale, failure modes, concurrency, latency bottlenecks, and strict architectural/technical precision.",
}


def generate_opening_question(
    company_name: str,
    role: str,
    resume_text: str,
    interview_type: str = "mixed",
    avoid_questions: list[str] | None = None,
    difficulty: str = "medium",
) -> str:
    """Turn 1: Warm AI Prep Coach welcome asking the candidate to introduce themselves first."""
    style = random.choice(_OPENING_STYLES)
    diff_label = difficulty if difficulty in _DIFFICULTY_GUIDANCE else "medium"
    avoid_block = (
        "\nAvoid phrasing similar to these recent openings:\n- " + "\n- ".join(avoid_questions[:6])
        if avoid_questions
        else ""
    )
    prompt = f"""You are an AI interview coach inside "AI Prep Coach" running a {diff_label}-level mock
interview practice session for a candidate preparing for a {role} role targeting {company_name}
(focus: "{interview_type}"). Tone: {style}.

Write your opening greeting in 2-3 natural spoken sentences:
1. Welcome them to their AI Prep Coach ({diff_label}-level) mock interview for the {role} role targeting {company_name}.
   NEVER say "welcome to {company_name}" or pretend to be a {company_name} employee — you are their
   AI Prep Coach interviewer running a realistic practice session.
2. Ask them to introduce themselves first — their background, what they've been building or
   working on, and what drew them to this field — before diving into their resume and projects.
{avoid_block}

CRITICAL RULES:
- Do NOT ask a technical or project question yet; Turn 1 is strictly a welcome and self-introduction.
- Output plain spoken English ONLY (no markdown, no bullet points, no asterisks, no labels).
- Keep it fresh, conversational, and under 55 words so it sounds natural when spoken aloud."""
    return _chat_completion(prompt, temperature=0.75, model=FAST_LLM_MODEL)


def evaluate_and_respond(
    company_name: str,
    role: str,
    resume_text: str,
    interview_type: str,
    turns_history: list[dict[str, Any]],
    current_question: str,
    candidate_answer: str,
    speech_metrics: dict[str, Any],
    turn_index: int,
    max_turns: int = 7,
    resume_projects: list[str] | None = None,
    avoid_questions: list[str] | None = None,
    difficulty: str = "medium",
    was_interrupted: bool = False,
) -> dict[str, Any]:
    """Evaluate answer correctness & communication, and improvise the next human response."""
    history_lines = []
    for t in turns_history[-8:]:
        history_lines.append(f"Interviewer: {t['question_text']}")
        if t.get("transcript"):
            history_lines.append(f"Candidate: {t['transcript']}")
    history_text = "\n".join(history_lines) if history_lines else "(opening turn)"

    resume_excerpt = (resume_text or "")[:4500]
    projects = resume_projects if resume_projects is not None else extract_resume_projects(resume_text)
    project_count = len(projects)
    projects_desc = (
        f"{project_count} project(s) in order: " + ", ".join(f"{i+1}. {p}" for i, p in enumerate(projects))
        if project_count > 0
        else "No explicit project list parsed; refer to their experience/projects directly from the resume excerpt."
    )
    is_final_turn = turn_index >= max_turns
    fresh_angle = random.choice(_PROBE_ANGLES)
    avoid_block = (
        "\nDo NOT repeat these questions asked in previous sessions:\n- " + "\n- ".join(avoid_questions[:10])
        if avoid_questions
        else ""
    )

    if turn_index == 1:
        stage_instruction = f"""CURRENT STAGE — Turn 1 was Self-Introduction; NOW moving to Turn 2 (Field Question):
- React warmly and briefly to 1 concrete detail from their self-introduction.
- Ask ONE fresh, natural question around their target field ({role}) — e.g., what excites
  them most in this field, how they approach solving hard problems in {role}, or a core
  concept from their background. Vary your angle from past sessions.
- Mention that next you'll walk through the projects on their resume together.
- Scoring note for Turn 1 intro: score "correctness_score" (60-95 for solid intros) based on
  how clearly and relevantly they presented their background for {role}."""
    elif turn_index == 2:
        if project_count > 0:
            stage_instruction = f"""CURRENT STAGE — Turn 2 was the Field Question; NOW moving to Turn 3 (Resume Project Walkthrough Start):
- Briefly acknowledge their answer on the field question.
- Explicitly tell them: you see {project_count} project(s) on their resume ({", ".join(projects)})
  and you'd like to hear about them in sequence.
- Start with the FIRST project ("{projects[0]}"): ask what problem it solved and how they built it."""
        else:
            stage_instruction = """CURRENT STAGE — Turn 2 was the Field Question; NOW moving to Turn 3 (Resume Walkthrough Start):
- Briefly acknowledge their answer on the field question.
- Transition to their resume and ask them to walk through their most recent project or
  experience — what problem it solved and how they built it."""
    elif is_final_turn:
        stage_instruction = f"""CURRENT STAGE — Final Turn ({turn_index} of {max_turns}) — Wrap-up:
- React warmly to 1 specific detail from their final answer.
- Thank them sincerely for practicing with AI Prep Coach and walking through their background
  and projects, and let them know their scorecard is ready."""
    else:
        stage_instruction = f"""CURRENT STAGE — Turn {turn_index} of {max_turns} (Sequential Resume Project & Follow-up Round):
- Act like a real human interviewer: first react naturally to 1 specific thing the candidate
  just said (never ignore their answer or jump abruptly).
- Resume projects on file: {projects_desc}
- Suggested fresh probing lens for this turn: {fresh_angle}
- Check the conversation history above to see which project is currently being discussed and
  which projects are next in sequence:
  * If they haven't yet explained HOW they built it, WHAT problem it solved, HOW they maintain/test/deploy
    it, or HOW it handles edge cases/errors/scale — ask ONE focused, natural follow-up probe on
    that missing angle for the current project.
  * If the current project has already been covered well, acknowledge it and smoothly move to
    the NEXT project in sequence!
  * Once all projects in sequence have been covered (if turns remain), ask a fresh role-fit or
    behavioral STAR question grounded in their project ownership or teamwork."""

    diff_key = difficulty if difficulty in _DIFFICULTY_GUIDANCE else "medium"
    diff_guidance = _DIFFICULTY_GUIDANCE[diff_key]
    interruption_note = (
        "\nINTERRUPTION CONTEXT: The candidate interrupted you while you were speaking. "
        "Respond naturally like a real human interviewer (e.g., 'Sure, go right ahead—' or "
        "'Good question—'), directly clarify what you're asking them to cover next (never talk "
        "as if you built their project), and keep the conversation flowing."
        if was_interrupted
        else ""
    )

    prompt = f"""You are a realistic, warm, sharp human-style interviewer inside AI Prep Coach
running a {diff_key}-level resume-round mock interview for a {role} candidate targeting {company_name}
(interview focus: {interview_type}, turn {turn_index} of {max_turns}).
Never pretend to be an employee at {company_name}.

Difficulty calibration: {diff_guidance}{interruption_note}

Ordered resume projects detected:
{projects_desc}

Candidate resume excerpt:
\"\"\"{resume_excerpt}\"\"\"

Conversation so far:
{history_text}

Current question you asked:
\"\"\"{current_question}\"\"\"

Candidate's latest spoken/typed response:
\"\"\"{candidate_answer}\"\"\"

Delivery telemetry: WPM={speech_metrics.get('wpm')}, fillers={speech_metrics.get('filler_count')}, long_pauses={speech_metrics.get('pause_count')}.

{stage_instruction}
{avoid_block}

Analyze what the candidate said and respond ONLY with a single JSON object (no markdown fences):
{{
  "is_clarification": <true ONLY if the candidate asked a clarifying question / asked to repeat / hasn't attempted the answer yet; false if they gave an answer>,
  "correctness_score": <integer 0-100 evaluating relevance, technical/behavioral accuracy, and depth, or null if is_clarification is true>,
  "communication_score": <integer 0-100 evaluating clarity, structure, and conciseness>,
  "feedback": "<1 crisp sentence summarizing overall turn performance>",
  "what_was_good": "<1-2 concise sentences highlighting what the candidate answered well>",
  "what_was_missing": "<1-2 concise sentences on missing depth, edge cases, structure, or metrics>",
  "better_answer": "<2-3 sentence example of a stronger, crisp answer grounded in their role/resume>",
  "spoken_reply": "<2-3 sentences of natural spoken English to be read aloud by the 3D interviewer. Follow the CURRENT STAGE instructions above. Sound like a real human in conversation — no markdown, no bullets, no labels, under 75 words.>"
}}"""

    raw = _chat_completion(prompt, temperature=0.65)
    try:
        parsed = _extract_json(raw)
    except Exception as e:
        logger.warning("evaluate_and_respond JSON parse fallback (%s): %r", e, raw)
        parsed = {
            "is_clarification": False,
            "correctness_score": 68,
            "communication_score": speech_metrics.get("communication_score", 70),
            "feedback": "Good explanation; try adding concrete metrics, maintenance details, and edge-case handling.",
            "what_was_good": "You gave a clear, direct response to the question.",
            "what_was_missing": "Concrete metrics, trade-offs, and edge-case handling could be more specific.",
            "better_answer": "Anchor your answer with one specific architecture choice, explain why you chose it over alternatives, and finish with a measurable outcome.",
            "spoken_reply": (
                "Thank you for walking me through your background and projects today. That wraps up our practice interview, and your scorecard is ready."
                if is_final_turn
                else "Thanks for sharing that. How did you maintain it over time and handle unexpected edge cases or failures?"
            ),
        }

    is_clarification = bool(parsed.get("is_clarification", False))
    corr = None if is_clarification else _safe_score(parsed.get("correctness_score"), 65)

    llm_comm = _safe_score(parsed.get("communication_score"), None)
    det_comm = int(speech_metrics.get("communication_score") or 70)
    if llm_comm is not None:
        blended_comm = max(0, min(100, int(round(0.6 * llm_comm + 0.4 * det_comm))))
    else:
        blended_comm = det_comm

    should_end = (not is_clarification) and is_final_turn
    feedback_str = str(parsed.get("feedback") or "").strip()
    good_str = str(parsed.get("what_was_good") or "").strip()
    missing_str = str(parsed.get("what_was_missing") or "").strip()
    better_str = str(parsed.get("better_answer") or "").strip()
    feedback_payload = json.dumps(
        {
            "summary": feedback_str,
            "what_was_good": good_str,
            "what_was_missing": missing_str,
            "better_answer": better_str,
        },
        ensure_ascii=False,
    )

    return {
        "is_clarification": is_clarification,
        "correctness_score": corr,
        "communication_score": blended_comm,
        "feedback": feedback_str,
        "feedback_payload": feedback_payload,
        "spoken_reply": re.sub(r"[`*_#]", "", str(parsed.get("spoken_reply") or "")).strip(),
        "should_end": should_end,
    }


def _readable_turn_feedback(raw_feedback: str) -> str:
    text = (raw_feedback or "").strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            parts = [obj.get("what_was_good"), obj.get("what_was_missing"), obj.get("summary")]
            joined = " ".join(str(p).strip() for p in parts if p and str(p).strip())
            if joined:
                return joined
        except Exception:
            pass
    return text


def generate_final_summary(
    company_name: str,
    role: str,
    turns: list[dict[str, Any]],
    proctor_events: list[dict[str, Any]],
    integrity_score: int,
) -> str:
    """Generate a concise post-interview scorecard summary across correctness, speaking, and integrity."""
    answered = [t for t in turns if t.get("transcript")]
    if not answered:
        return "Interview ended before any answers were submitted."

    turns_text = "\n".join(
        f"Q{t['turn_index']}: {t['question_text']}\n"
        f"Answer: {t.get('transcript', '')[:400]}\n"
        f"Scores -> Correctness: {t.get('correctness_score')}, Confidence: {t.get('confidence_score')}, "
        f"WPM: {t.get('wpm')}, Fillers: {t.get('filler_count')}\n"
        f"Feedback: {_readable_turn_feedback(t.get('feedback_text', ''))}"
        for t in answered
    )
    event_summary = (
        ", ".join(f"{e['event_type']} ({e['severity']})" for e in proctor_events[:15])
        if proctor_events
        else "No suspicious activity flagged"
    )

    prompt = f"""You are a hiring panel lead summarizing a mock interview for {role} at {company_name}.

Turns:
{turns_text}

Proctoring integrity score: {integrity_score}/100 ({event_summary}).

Write a concise, actionable evaluation (under 180 words) with short plain-text sections:
- Strengths
- Areas to Improve (technical accuracy + speaking delivery)
- Next Practice Focus"""
    return _chat_completion(prompt, temperature=0.3)
