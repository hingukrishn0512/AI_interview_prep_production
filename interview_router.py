import asyncio
import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

import interview_engine as ie
import recording_storage as rs
from auth import current_user
from db.models import ChatSession, InterviewRecording, InterviewTurn, MockInterview, ProctorEvent
from db.session import get_db
from ratelimit import chat_per_day, chat_per_minute, global_ai_per_day, recording_per_hour, tts_per_minute

logger = logging.getLogger("interview_coach.interview_api")

router = APIRouter(tags=["interview"])

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB (~several minutes of webm/opus speech)
MAX_RECORDING_BYTES = 25 * 1024 * 1024  # 25 MB max video recording per session
DEFAULT_MAX_TURNS = 7
SEVERITY_PENALTY = {"low": 2, "medium": 4, "high": 6}
_PROJECTS_CACHE: dict[str, list[str]] = {}
_AVOID_CACHE: dict[str, list[str]] = {}


def _audio_filename(upload: UploadFile) -> str:
    """Return a fixed safe audio filename based strictly on allowlisted MIME types."""
    ct = (upload.content_type or "").lower()
    if "mp4" in ct or "m4a" in ct:
        return "answer.mp4"
    if "ogg" in ct:
        return "answer.ogg"
    if "wav" in ct:
        return "answer.wav"
    return "answer.webm"


def _compute_max_turns(projects: list[str]) -> int:
    # Turn 1: Intro, Turn 2: Field question, Turns 3..N-1: Sequential projects + follow-ups, Final: Wrap-up
    return min(max(6, 3 + len(projects)), 8)


def _get_cached_projects(interview_id: str, resume_text: str) -> list[str]:
    if interview_id in _PROJECTS_CACHE:
        return _PROJECTS_CACHE[interview_id]
    projects = ie.extract_resume_projects(resume_text)
    if len(_PROJECTS_CACHE) >= 200:
        _PROJECTS_CACHE.pop(next(iter(_PROJECTS_CACHE)))
    _PROJECTS_CACHE[interview_id] = projects
    return projects


class StartInterviewIn(BaseModel):
    session_id: str
    interview_type: str = Field(
        default="mixed",
        pattern="^(mixed|technical|behavioral|system_design|ml_genai|sql)$",
    )
    difficulty: str = Field(default="medium", pattern="^(easy|medium|hard)$")


class TtsIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=1500)


class ProctorEventIn(BaseModel):
    event_type: str = Field(..., min_length=1, max_length=50)
    severity: str = Field(default="medium", pattern="^(low|medium|high)$")
    detail: str | None = Field(default=None, max_length=255)
    duration_ms: int | None = Field(default=None, ge=0, le=3600000)


class ProctorBatchIn(BaseModel):
    events: list[ProctorEventIn] = Field(..., min_length=1, max_length=50)


def _parse_company_role_from_title(title: str) -> tuple[str, str]:
    if " @ " in title:
        role, company = title.split(" @ ", 1)
        return company.strip(), role.strip()
    return "Target Company", (title or "Software Engineer").strip()


async def _load_session_context(session_row: ChatSession) -> tuple[str, str, str, str]:
    """Pull company_name, role, resume_text, and job_description from LangGraph checkpoint."""
    import main as app_main

    company_name, role = _parse_company_role_from_title(session_row.title)
    resume_text = ""
    job_description = ""

    if app_main.is_ready():
        try:
            snapshot = await asyncio.to_thread(
                app_main.compiled_graph.get_state,
                {"configurable": {"thread_id": str(session_row.id)}},
            )
            if snapshot and snapshot.values:
                company_name = snapshot.values.get("company_name") or company_name
                role = snapshot.values.get("role") or role
                resume_text = snapshot.values.get("resume_text") or ""
                job_description = snapshot.values.get("job_description") or ""
        except Exception as e:
            logger.warning("Could not read checkpoint context for %s: %s", session_row.id, e)

    return company_name, role, resume_text, job_description


def _unpack_session_context(ctx: tuple[str, ...]) -> tuple[str, str, str, str]:
    company_name = ctx[0] if len(ctx) > 0 else "Target Company"
    role = ctx[1] if len(ctx) > 1 else "Software Engineer"
    resume_text = ctx[2] if len(ctx) > 2 else ""
    job_description = ctx[3] if len(ctx) > 3 else ""
    return company_name, role, resume_text, job_description


async def _get_owned_interview(
    db: AsyncSession,
    interview_id: str,
    user_sub: str,
    with_children: bool = True,
) -> MockInterview:
    try:
        iid = uuid.UUID(interview_id)
        uid = uuid.UUID(str(user_sub))
    except ValueError:
        raise HTTPException(status_code=404, detail="Interview not found.")

    stmt = select(MockInterview).where(MockInterview.id == iid, MockInterview.user_id == uid)
    if with_children:
        stmt = stmt.options(
            selectinload(MockInterview.turns),
            selectinload(MockInterview.proctor_events),
            selectinload(MockInterview.session),
        )
    row = await db.scalar(stmt)
    if not row:
        raise HTTPException(status_code=404, detail="Interview not found.")
    return row


def _serialize_report(interview: MockInterview) -> dict:
    turns = sorted(interview.turns or [], key=lambda t: t.turn_index)
    events = sorted(interview.proctor_events or [], key=lambda e: e.occurred_at)
    return {
        "interview_id": str(interview.id),
        "session_id": str(interview.session_id),
        "interview_type": interview.interview_type,
        "difficulty": interview.difficulty,
        "status": interview.status,
        "question_count": interview.question_count,
        "overall_score": interview.overall_score,
        "correctness_score": interview.correctness_score,
        "confidence_score": interview.confidence_score,
        "communication_score": interview.communication_score,
        "integrity_score": interview.integrity_score,
        "summary_feedback": interview.summary_feedback,
        "started_at": interview.started_at,
        "ended_at": interview.ended_at,
        "turns": [
            {
                "turn_index": t.turn_index,
                "question_text": t.question_text,
                "transcript": t.transcript,
                "duration_sec": t.duration_sec,
                "wpm": t.wpm,
                "filler_count": t.filler_count,
                "pause_count": t.pause_count,
                "audio_stability": t.audio_stability,
                "correctness_score": t.correctness_score,
                "confidence_score": t.confidence_score,
                "communication_score": t.communication_score,
                "feedback_text": t.feedback_text,
            }
            for t in turns
        ],
        "proctor_events": [
            {
                "event_type": e.event_type,
                "severity": e.severity,
                "detail": e.detail,
                "duration_ms": e.duration_ms,
                "occurred_at": e.occurred_at,
            }
            for e in events
        ],
    }


async def _finalize_interview(
    db: AsyncSession,
    interview: MockInterview,
    company_name: str,
    role: str,
) -> dict:
    turns = sorted(interview.turns or [], key=lambda t: t.turn_index)
    events = sorted(interview.proctor_events or [], key=lambda e: e.occurred_at)
    answered = [t for t in turns if t.transcript]

    def _avg(vals: list[int | None]) -> int | None:
        clean = [v for v in vals if v is not None]
        return int(round(sum(clean) / len(clean))) if clean else None

    corr = _avg([t.correctness_score for t in answered])
    conf = _avg([t.confidence_score for t in answered])
    comm = _avg([t.communication_score for t in answered])
    integ = interview.integrity_score if interview.integrity_score is not None else 100

    if answered:
        c_val = corr if corr is not None else 60
        cf_val = conf if conf is not None else 60
        cm_val = comm if comm is not None else 60
        overall = int(round(0.45 * c_val + 0.25 * cf_val + 0.20 * cm_val + 0.10 * integ))
    else:
        overall = None

    turns_payload = [
        {
            "turn_index": t.turn_index,
            "question_text": t.question_text,
            "transcript": t.transcript,
            "correctness_score": t.correctness_score,
            "confidence_score": t.confidence_score,
            "wpm": t.wpm,
            "filler_count": t.filler_count,
            "feedback_text": t.feedback_text,
        }
        for t in turns
    ]
    events_payload = [{"event_type": e.event_type, "severity": e.severity} for e in events]

    interview_id_str = str(interview.id)
    user_id_str = str(interview.user_id)

    await db.rollback()
    try:
        summary = await asyncio.to_thread(
            ie.generate_final_summary, company_name, role, turns_payload, events_payload, integ
        )
    except Exception as e:
        logger.warning("Final summary LLM failed: %s", e)
        summary = "Interview completed. Review your per-question scores and speaking delivery metrics below."

    row = await db.get(MockInterview, uuid.UUID(interview_id_str))
    if not row:
        raise HTTPException(status_code=404, detail="Interview not found.")
    row.correctness_score = corr
    row.confidence_score = conf
    row.communication_score = comm
    row.overall_score = overall
    row.summary_feedback = summary
    row.status = "completed"
    row.ended_at = datetime.now(timezone.utc)
    await db.commit()

    reloaded = await _get_owned_interview(db, interview_id_str, user_id_str, with_children=True)
    return _serialize_report(reloaded)


@router.post("/interview/start", dependencies=[Depends(global_ai_per_day), Depends(chat_per_day)])
async def start_interview(
    body: StartInterviewIn,
    user: dict = Depends(chat_per_minute),
    db: AsyncSession = Depends(get_db),
):
    try:
        sid = uuid.UUID(body.session_id)
        uid = uuid.UUID(str(user["sub"]))
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found.")

    session_row = await db.scalar(
        select(ChatSession).where(ChatSession.id == sid, ChatSession.user_id == uid)
    )
    if not session_row:
        raise HTTPException(status_code=404, detail="Session not found.")

    company_name, role, resume_text, job_description = _unpack_session_context(
        await _load_session_context(session_row)
    )

    # Fetch recent questions asked to this user in prior interviews so each interview feels fresh.
    recent_q_rows = await db.scalars(
        select(InterviewTurn.question_text)
        .join(MockInterview, InterviewTurn.interview_id == MockInterview.id)
        .where(MockInterview.user_id == uid)
        .order_by(InterviewTurn.created_at.desc())
        .limit(12)
    )
    avoid_questions = [q for q in recent_q_rows if q]
    await db.rollback()

    try:
        opening_q = await asyncio.to_thread(
            ie.generate_opening_question,
            company_name,
            role,
            resume_text,
            body.interview_type,
            avoid_questions,
            body.difficulty,
            job_description,
        )
        projects, audio_b64 = await asyncio.gather(
            asyncio.to_thread(ie.extract_resume_projects, resume_text),
            ie.synthesize_speech_b64(opening_q, timeout_sec=6.0),
        )
    except ie.ProviderRateLimitError as e:
        logger.warning("Interview start rate-limited: %s", e)
        raise HTTPException(
            status_code=503,
            detail="The AI service is busy right now. Wait a few seconds and try starting again.",
            headers={"Retry-After": "15"},
        )
    except Exception as e:
        logger.error("Failed to generate opening interview question: %s", e)
        raise HTTPException(status_code=503, detail="Couldn't start the interview AI right now. Try again shortly.")

    max_turns = _compute_max_turns(projects)

    interview = MockInterview(
        session_id=sid,
        user_id=uid,
        interview_type=body.interview_type,
        difficulty=body.difficulty,
        status="in_progress",
        question_count=1,
        integrity_score=100,
    )
    db.add(interview)
    await db.flush()

    if len(_PROJECTS_CACHE) >= 200:
        _PROJECTS_CACHE.pop(next(iter(_PROJECTS_CACHE)))
    _PROJECTS_CACHE[str(interview.id)] = projects
    if len(_AVOID_CACHE) >= 200:
        _AVOID_CACHE.pop(next(iter(_AVOID_CACHE)))
    _AVOID_CACHE[str(interview.id)] = avoid_questions

    first_turn = InterviewTurn(
        interview_id=interview.id,
        turn_index=1,
        question_text=opening_q,
    )
    db.add(first_turn)
    await db.commit()

    return {
        "interview_id": str(interview.id),
        "session_id": str(sid),
        "interview_type": body.interview_type,
        "difficulty": body.difficulty,
        "company_name": company_name,
        "role": role,
        "turn_index": 1,
        "max_turns": max_turns,
        "projects_detected": projects,
        "question_text": opening_q,
        "audio_b64": audio_b64,
    }


@router.post("/interview/tts", dependencies=[Depends(chat_per_day)])
async def tts_audio(
    body: TtsIn,
    user: dict = Depends(tts_per_minute),
):
    try:
        mp3_bytes = await asyncio.wait_for(ie.synthesize_speech(body.text), timeout=12.0)
    except Exception as e:
        logger.warning("Edge TTS unavailable: %s", e)
        raise HTTPException(status_code=503, detail="Voice synthesis unavailable")

    if not mp3_bytes:
        raise HTTPException(status_code=503, detail="Empty audio output")
    return Response(content=mp3_bytes, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@router.post("/interview/{interview_id}/answer", dependencies=[Depends(global_ai_per_day), Depends(chat_per_day)])
async def submit_interview_answer(
    interview_id: str,
    audio: UploadFile | None = File(None),
    transcript_override: str = Form("", max_length=4000),
    duration_sec: float | None = Form(None),
    audio_stability: int | None = Form(None),
    was_interrupted: bool = Form(False),
    user: dict = Depends(chat_per_minute),
    db: AsyncSession = Depends(get_db),
):
    interview = await _get_owned_interview(db, interview_id, user["sub"])
    if interview.status != "in_progress":
        raise HTTPException(status_code=400, detail="This interview is already completed.")

    turns = sorted(interview.turns or [], key=lambda t: t.turn_index)
    if not turns:
        raise HTTPException(status_code=400, detail="No active question found.")
    active_turn = turns[-1]

    company_name, role, resume_text, job_description = _unpack_session_context(
        await _load_session_context(interview.session)
    )
    interview_type = interview.interview_type
    difficulty = interview.difficulty or "medium"
    active_turn_id = active_turn.id
    active_turn_index = active_turn.turn_index
    current_question = active_turn.question_text
    turns_history = [
        {"question_text": t.question_text, "transcript": t.transcript}
        for t in turns[:-1]
    ]

    audio_bytes = b""
    filename = "answer.webm"
    if audio is not None:
        audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Audio clip is too large (max 10 MB).")
        filename = _audio_filename(audio)

    interview_uuid = interview.id
    await db.rollback()

    segments: list[dict] = []
    whisper_duration = None
    transcript = transcript_override.strip()

    if audio_bytes:
        try:
            stt = await asyncio.to_thread(ie.transcribe_audio, audio_bytes, filename)
            if stt["text"]:
                transcript = stt["text"]
            segments = stt["segments"]
            whisper_duration = stt["duration"]
        except ie.ProviderRateLimitError as e:
            logger.warning("Whisper rate-limited for interview %s: %s", interview_id, e)
            if not transcript:
                raise HTTPException(
                    status_code=503,
                    detail="Speech service is busy right now. Your answer is kept — wait a few seconds and click Retry.",
                    headers={"Retry-After": "15"},
                )
        except Exception as e:
            logger.error("Whisper transcription failed (size=%d, filename=%s): %s", len(audio_bytes), filename, e)
            if not transcript:
                raise HTTPException(
                    status_code=503,
                    detail="Speech transcription failed. Please click Retry or type your answer.",
                )

    if not transcript:
        raise HTTPException(status_code=400, detail="No speech or text detected in your answer.")

    effective_dur = duration_sec if duration_sec and duration_sec > 0 else whisper_duration
    metrics = ie.analyze_speech_delivery(transcript, segments, effective_dur, audio_stability)

    projects = await asyncio.to_thread(_get_cached_projects, str(interview_uuid), resume_text)
    max_turns = _compute_max_turns(projects)
    avoid_questions = _AVOID_CACHE.get(str(interview_uuid), [])

    try:
        eval_res = await asyncio.to_thread(
            ie.evaluate_and_respond,
            company_name,
            role,
            resume_text,
            interview_type,
            turns_history,
            current_question,
            transcript,
            metrics,
            active_turn_index,
            max_turns,
            projects,
            avoid_questions,
            difficulty,
            was_interrupted,
            job_description,
        )
    except ie.ProviderRateLimitError as e:
        logger.warning("Interview evaluation rate-limited for %s: %s", interview_id, e)
        raise HTTPException(
            status_code=503,
            detail="The AI service is busy right now. Your answer is kept — wait a few seconds and click Retry.",
            headers={"Retry-After": "15"},
        )
    except Exception as e:
        logger.exception("Interview evaluation failed for %s: %s", interview_id, e)
        raise HTTPException(status_code=503, detail="AI interviewer could not evaluate right now. Click Retry to resend.")

    try:
        interview_row = await db.get(MockInterview, interview_uuid)
        turn_row = await db.get(InterviewTurn, active_turn_id)
        if not interview_row or not turn_row:
            raise HTTPException(status_code=404, detail="Interview turn not found.")

        if eval_res["is_clarification"]:
            turn_row.question_text = eval_res["spoken_reply"]
            await db.commit()
            reply_audio_b64 = await ie.synthesize_speech_b64(eval_res["spoken_reply"], timeout_sec=6.0)
            return {
                "is_clarification": True,
                "transcript": transcript,
                "metrics": metrics,
                "correctness_score": None,
                "confidence_score": metrics["confidence_score"],
                "communication_score": eval_res["communication_score"],
                "feedback": eval_res["feedback"],
                "spoken_reply": eval_res["spoken_reply"],
                "audio_b64": reply_audio_b64,
                "next_turn_index": active_turn_index,
                "max_turns": max_turns,
                "should_end": False,
                "report": None,
            }

        turn_row.transcript = transcript
        turn_row.duration_sec = metrics["duration_sec"]
        turn_row.wpm = metrics["wpm"]
        turn_row.filler_count = metrics["filler_count"]
        turn_row.pause_count = metrics["pause_count"]
        turn_row.audio_stability = metrics["audio_stability"]
        turn_row.correctness_score = eval_res["correctness_score"]
        turn_row.confidence_score = metrics["confidence_score"]
        turn_row.communication_score = eval_res["communication_score"]
        turn_row.feedback_text = eval_res.get("feedback_payload") or eval_res["feedback"]

        next_turn_index = active_turn_index
        if not eval_res["should_end"]:
            next_turn_index = active_turn_index + 1
            interview_row.question_count = next_turn_index
            db.add(
                InterviewTurn(
                    interview_id=interview_uuid,
                    turn_index=next_turn_index,
                    question_text=eval_res["spoken_reply"],
                )
            )

        await db.commit()
    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        logger.exception("Failed saving interview turn %s: %s", interview_id, e)
        raise HTTPException(status_code=500, detail="Couldn't save your answer. Please try again.")

    report = None
    if eval_res["should_end"]:
        loaded = await _get_owned_interview(db, interview_id, user["sub"], with_children=True)
        report = await _finalize_interview(db, loaded, company_name, role)

    reply_audio_b64 = await ie.synthesize_speech_b64(eval_res["spoken_reply"], timeout_sec=6.0)

    return {
        "is_clarification": False,
        "transcript": transcript,
        "metrics": metrics,
        "correctness_score": eval_res["correctness_score"],
        "confidence_score": metrics["confidence_score"],
        "communication_score": eval_res["communication_score"],
        "feedback": eval_res["feedback"],
        "spoken_reply": eval_res["spoken_reply"],
        "audio_b64": reply_audio_b64,
        "next_turn_index": next_turn_index,
        "max_turns": max_turns,
        "should_end": eval_res["should_end"],
        "report": report,
    }


@router.post("/interview/{interview_id}/proctor-events")
async def record_proctor_events(
    interview_id: str,
    body: ProctorBatchIn,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    interview = await _get_owned_interview(db, interview_id, user["sub"])
    if interview.status != "in_progress":
        return {"integrity_score": interview.integrity_score, "total_events": len(interview.proctor_events or [])}

    for ev in body.events:
        db.add(
            ProctorEvent(
                interview_id=interview.id,
                event_type=ev.event_type,
                severity=ev.severity,
                detail=ev.detail,
                duration_ms=ev.duration_ms,
            )
        )

    await db.flush()
    all_events = await db.scalars(select(ProctorEvent).where(ProctorEvent.interview_id == interview.id))
    events_list = list(all_events)
    total_penalty = sum(SEVERITY_PENALTY.get(e.severity, 8) for e in events_list)
    interview.integrity_score = max(0, 100 - total_penalty)
    await db.commit()

    return {"integrity_score": interview.integrity_score, "total_events": len(events_list)}


@router.post("/interview/{interview_id}/finish")
async def finish_interview(
    interview_id: str,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    interview = await _get_owned_interview(db, interview_id, user["sub"])
    if interview.status == "completed":
        return _serialize_report(interview)

    company_name, role, _, _ = _unpack_session_context(await _load_session_context(interview.session))
    return await _finalize_interview(db, interview, company_name, role)


@router.get("/interview/{interview_id}/report")
async def get_interview_report(
    interview_id: str,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    interview = await _get_owned_interview(db, interview_id, user["sub"])
    return _serialize_report(interview)


@router.get("/sessions/{thread_id}/interviews")
async def list_session_interviews(
    thread_id: str,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        sid = uuid.UUID(thread_id)
        uid = uuid.UUID(str(user["sub"]))
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found.")

    rows = await db.scalars(
        select(MockInterview)
        .where(MockInterview.session_id == sid, MockInterview.user_id == uid)
        .order_by(MockInterview.started_at.desc())
    )
    return [
        {
            "id": str(r.id),
            "interview_type": r.interview_type,
            "status": r.status,
            "overall_score": r.overall_score,
            "correctness_score": r.correctness_score,
            "confidence_score": r.confidence_score,
            "communication_score": r.communication_score,
            "integrity_score": r.integrity_score,
            "started_at": r.started_at,
        }
        for r in rows
    ]


@router.post("/interview/{interview_id}/recording")
async def upload_interview_recording(
    interview_id: str,
    video: UploadFile = File(...),
    duration_sec: float | None = Form(None),
    user: dict = Depends(recording_per_hour),
    db: AsyncSession = Depends(get_db),
):
    interview = await _get_owned_interview(db, interview_id, user["sub"])
    data = await video.read(MAX_RECORDING_BYTES + 1)
    if len(data) > MAX_RECORDING_BYTES:
        raise HTTPException(status_code=413, detail="Video recording exceeds 25 MB limit.")
    if len(data) < 256:
        raise HTTPException(status_code=400, detail="Video recording was empty.")

    raw_mime = (video.content_type or "video/webm").split(";")[0].strip().lower()
    mime_type = raw_mime if raw_mime in ("video/webm", "video/mp4") else "video/webm"
    title = interview.session.title if interview.session else "Mock Interview Recording"
    uid = uuid.UUID(str(user["sub"]))
    rec_id = uuid.uuid4()
    expires_at = rs.compute_recording_expiry()

    rec = InterviewRecording(
        id=rec_id,
        user_id=uid,
        session_id=interview.session_id,
        interview_id=interview.id,
        title=title[:200],
        interview_type=interview.interview_type,
        difficulty=interview.difficulty or "medium",
        duration_sec=round(duration_sec, 1) if duration_sec else None,
        size_bytes=len(data),
        mime_type=mime_type,
        video_data=data,
        expires_at=expires_at,
    )
    db.add(rec)
    await db.commit()
    await db.refresh(rec, attribute_names=["id", "created_at"])

    return {
        "id": str(rec.id),
        "interview_id": str(interview.id),
        "title": rec.title,
        "interview_type": rec.interview_type,
        "difficulty": rec.difficulty,
        "duration_sec": rec.duration_sec,
        "size_bytes": rec.size_bytes,
        "mime_type": rec.mime_type,
        "expires_at": rec.expires_at,
        "created_at": rec.created_at,
    }


@router.get("/recordings")
async def list_account_recordings(
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        await rs.cleanup_expired_recordings_async(db)
    except Exception as exc:
        logger.warning("Expired recording cleanup skipped during list: %s", exc)

    uid = uuid.UUID(str(user["sub"]))
    now = datetime.now(timezone.utc)
    stmt = (
        select(
            InterviewRecording.id,
            InterviewRecording.interview_id,
            InterviewRecording.session_id,
            InterviewRecording.title,
            InterviewRecording.interview_type,
            InterviewRecording.difficulty,
            InterviewRecording.duration_sec,
            InterviewRecording.size_bytes,
            InterviewRecording.mime_type,
            InterviewRecording.expires_at,
            InterviewRecording.created_at,
        )
        .where(
            InterviewRecording.user_id == uid,
            or_(InterviewRecording.expires_at.is_(None), InterviewRecording.expires_at > now),
        )
        .order_by(InterviewRecording.created_at.desc())
        .limit(50)
    )
    rows = (await db.execute(stmt)).all()
    return [
        {
            "id": str(r.id),
            "interview_id": str(r.interview_id) if r.interview_id else None,
            "session_id": str(r.session_id) if r.session_id else None,
            "title": r.title,
            "interview_type": r.interview_type,
            "difficulty": r.difficulty,
            "duration_sec": r.duration_sec,
            "size_bytes": r.size_bytes,
            "mime_type": r.mime_type,
            "expires_at": r.expires_at or rs.compute_recording_expiry(r.created_at),
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/recordings/{recording_id}/video")
async def stream_recording_video(
    recording_id: str,
    request: Request,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        rid = uuid.UUID(recording_id)
        uid = uuid.UUID(str(user["sub"]))
    except ValueError:
        raise HTTPException(status_code=404, detail="Recording not found.")

    rec = await db.scalar(
        select(InterviewRecording).where(InterviewRecording.id == rid, InterviewRecording.user_id == uid)
    )
    if not rec:
        raise HTTPException(status_code=404, detail="Recording not found.")

    if rec.expires_at:
        exp = rec.expires_at if rec.expires_at.tzinfo else rec.expires_at.replace(tzinfo=timezone.utc)
        if exp <= datetime.now(timezone.utc):
            raise HTTPException(status_code=404, detail="This recording expired after 30 days.")

    ext = "mp4" if rec.mime_type == "video/mp4" else "webm"
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=3600",
        "Content-Disposition": f'inline; filename="interview-{recording_id}.{ext}"',
    }
    range_header = request.headers.get("range")
    req_range = range_header if (range_header and range_header.startswith("bytes=")) else None

    data = rec.video_data or b""
    if not data:
        raise HTTPException(status_code=404, detail="Recording video is no longer available.")
    total = len(data)
    if req_range:
        spec = req_range[6:].split(",")[0].strip()
        start_str, _, end_str = spec.partition("-")
        try:
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else total - 1
        except ValueError:
            start, end = 0, total - 1
        start = max(0, min(start, total - 1))
        end = max(start, min(end, total - 1))
        chunk = data[start : end + 1]
        headers["Content-Range"] = f"bytes {start}-{end}/{total}"
        headers["Content-Length"] = str(len(chunk))
        return Response(content=chunk, status_code=206, media_type=rec.mime_type, headers=headers)

    headers["Content-Length"] = str(total)
    return Response(content=data, status_code=200, media_type=rec.mime_type, headers=headers)


@router.delete("/recordings/{recording_id}")
async def delete_recording(
    recording_id: str,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        rid = uuid.UUID(recording_id)
        uid = uuid.UUID(str(user["sub"]))
    except ValueError:
        raise HTTPException(status_code=404, detail="Recording not found.")

    rec = await db.scalar(
        select(InterviewRecording).where(InterviewRecording.id == rid, InterviewRecording.user_id == uid)
    )
    if not rec:
        raise HTTPException(status_code=404, detail="Recording not found.")

    await db.delete(rec)
    await db.commit()
    return {"status": "ok"}
