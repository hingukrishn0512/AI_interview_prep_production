import json
import logging
import os
import re
from typing import Any

import edge_tts
from groq import Groq

logger = logging.getLogger("interview_coach.interview")

INTERVIEW_LLM_MODEL = os.getenv("INTERVIEW_LLM_MODEL", "openai/gpt-oss-120b")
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
    return Groq()


def _extract_json(raw: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    text = match.group(0) if match else raw
    return json.loads(text)


def _chat_completion(prompt: str, temperature: float = 0.35) -> str:
    client = _get_groq_client()
    resp = client.chat.completions.create(
        model=INTERVIEW_LLM_MODEL,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return (resp.choices[0].message.content or "").strip()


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


def generate_opening_question(
    company_name: str,
    role: str,
    resume_text: str,
    interview_type: str = "mixed",
) -> str:
    """Generate a natural, spoken opening question calibrated to resume, company, and role."""
    resume_excerpt = (resume_text or "")[:3500]
    prompt = f"""You are a senior interviewer at {company_name} conducting a live voice mock
interview for a {role} candidate. The interview focus is "{interview_type}".

Candidate resume excerpt:
\"\"\"{resume_excerpt}\"\"\"

Start the interview warmly and naturally in 2-3 spoken sentences:
1. Briefly welcome the candidate by acknowledging the {role} interview at {company_name}.
2. Ask your opening question right away — reference a real project or skill from their
   resume if available, or ask them to walk through the most relevant system/project they built.

CRITICAL RULES:
- Output plain spoken English ONLY (no markdown, no bullet points, no asterisks, no labels).
- Keep it concise (under 65 words) so it sounds natural when read aloud by an avatar."""
    return _chat_completion(prompt, temperature=0.4)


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
    max_turns: int = 5,
) -> dict[str, Any]:
    """Evaluate answer correctness & communication, and improvise the next human response."""
    history_lines = []
    for t in turns_history[-6:]:
        history_lines.append(f"Interviewer: {t['question_text']}")
        if t.get("transcript"):
            history_lines.append(f"Candidate: {t['transcript']}")
    history_text = "\n".join(history_lines) if history_lines else "(opening turn)"

    resume_excerpt = (resume_text or "")[:2500]
    is_final_turn = turn_index >= max_turns

    prompt = f"""You are a senior human interviewer at {company_name} interviewing a candidate for {role}
(interview type: {interview_type}, turn {turn_index} of {max_turns}).

Candidate resume excerpt:
\"\"\"{resume_excerpt}\"\"\"

Conversation so far:
{history_text}

Current question you asked:
\"\"\"{current_question}\"\"\"

Candidate's latest spoken/typed response:
\"\"\"{candidate_answer}\"\"\"

Delivery telemetry: WPM={speech_metrics.get('wpm')}, fillers={speech_metrics.get('filler_count')}, long_pauses={speech_metrics.get('pause_count')}.

Analyze what the candidate said and respond ONLY with a single JSON object (no markdown fences):
{{
  "is_clarification": <true if the candidate only asked a clarifying question / asked to repeat / hasn't attempted the answer yet; false if they gave an answer>,
  "correctness_score": <integer 0-100 evaluating technical/behavioral accuracy and depth, or null if is_clarification is true>,
  "communication_score": <integer 0-100 evaluating clarity, structure (e.g. STAR or logical flow), and conciseness>,
  "feedback": "<1-2 crisp sentences of written coaching feedback on what was strong and what was missing or inaccurate>",
  "spoken_reply": "<2-3 sentences of natural spoken English to read aloud. Acknowledge a specific detail from their answer; if is_clarification is true, answer their question clearly and invite them to answer; else if turn_index >= max_turns ({is_final_turn}), wrap up warmly thanking them and saying you have everything needed; otherwise improvise a natural follow-up probe OR transition to the next calibrated question for {role} at {company_name}. No markdown, no bullets, under 70 words.>"
}}"""

    raw = _chat_completion(prompt, temperature=0.3)
    try:
        parsed = _extract_json(raw)
    except Exception as e:
        logger.warning("evaluate_and_respond JSON parse fallback (%s): %r", e, raw)
        parsed = {
            "is_clarification": False,
            "correctness_score": 65,
            "communication_score": speech_metrics.get("communication_score", 70),
            "feedback": "Good effort addressing the prompt; try adding more concrete metrics and edge-case analysis.",
            "spoken_reply": (
                "Thank you for walking through that. That wraps up our questions for today, and your scorecard is ready."
                if is_final_turn
                else "Thanks for sharing that perspective. Building on what you just described, what was the hardest technical trade-off or bottleneck you had to solve there?"
            ),
        }

    is_clarification = bool(parsed.get("is_clarification", False))
    corr = parsed.get("correctness_score")
    if corr is not None:
        corr = max(0, min(100, int(corr)))

    llm_comm = parsed.get("communication_score")
    det_comm = int(speech_metrics.get("communication_score") or 70)
    if llm_comm is not None:
        blended_comm = max(0, min(100, int(round(0.6 * int(llm_comm) + 0.4 * det_comm))))
    else:
        blended_comm = det_comm

    should_end = (not is_clarification) and is_final_turn

    return {
        "is_clarification": is_clarification,
        "correctness_score": corr,
        "communication_score": blended_comm,
        "feedback": str(parsed.get("feedback") or "").strip(),
        "spoken_reply": re.sub(r"[`*_#]", "", str(parsed.get("spoken_reply") or "")).strip(),
        "should_end": should_end,
    }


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
        f"Feedback: {t.get('feedback_text', '')}"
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
