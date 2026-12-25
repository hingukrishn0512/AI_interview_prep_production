"""Per-user and per-IP rate limiting backed by Redis (fixed windows) with in-memory fallback.

Supports both standard redis:// (local/Render Valkey) and TLS rediss:// (Upstash).
INCR + EXPIRE run in one transaction, so a counter can never be left without
an expiry. If Redis is unconfigured or unreachable, an in-memory fixed-window
counter enforces the limit per process instead of leaving routes unprotected.
"""
import asyncio
import logging
import time

import redis.asyncio as redis
import structlog
from fastapi import Depends, HTTPException, Request

from auth import current_user
from config import settings

logger = logging.getLogger("interview_coach.ratelimit")

_redis_url = settings.redis_url.strip()
redis_client = (
    redis.from_url(
        _redis_url,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    )
    if _redis_url
    else None
)
if redis_client is None:
    logger.warning("REDIS_URL is not set; using in-memory fallback rate limiter.")

_mem_lock = asyncio.Lock()
_mem_counters: dict[str, tuple[int, int]] = {}


async def _mem_incr(key: str, window_seconds: int) -> int:
    now = int(time.time())
    async with _mem_lock:
        if len(_mem_counters) > 10000:
            expired = [k for k, (_, exp) in _mem_counters.items() if exp <= now]
            for k in expired:
                _mem_counters.pop(k, None)
        count, exp = _mem_counters.get(key, (0, now + window_seconds))
        if exp <= now:
            count = 0
            exp = now + window_seconds
        count += 1
        _mem_counters[key] = (count, exp)
        return count


async def _increment_window(key: str, window_seconds: int) -> int:
    if redis_client is not None:
        try:
            async with redis_client.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, window_seconds)
                count, _ = await pipe.execute()
            return int(count)
        except Exception as e:
            logger.warning("Redis rate limiter failed, using memory fallback: %s", e)
    return await _mem_incr(key, window_seconds)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if fwd:
        return fwd[:64]
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


def rate_limit(name: str, limit: int, window_seconds: int, message: str):
    """Builds a per-user FastAPI dependency returning claims, or raising 429."""

    async def dependency(
        request: Request,
        user: dict = Depends(current_user),
    ) -> dict:
        user_id = str(user["sub"])
        request.state.user_id = user_id
        structlog.contextvars.bind_contextvars(user_id=user_id)

        now = int(time.time())
        key = f"rl:{name}:{user_id}:{now // window_seconds}"
        count = await _increment_window(key, window_seconds)

        if count > limit:
            retry_after = max(window_seconds - (now % window_seconds), 1)
            logger.info(
                "rate_limited limit=%s window=%s name=%s retry_after=%s",
                limit, window_seconds, name, retry_after,
            )
            raise HTTPException(
                status_code=429,
                detail=f"{message} Try again in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )
        return user

    return dependency


def ip_rate_limit(name: str, limit: int, window_seconds: int, message: str):
    """Builds a per-IP FastAPI dependency for login/signup and public auth calls."""

    async def dependency(request: Request) -> None:
        now = int(time.time())
        ip = _client_ip(request)
        key = f"rl:ip:{name}:{ip}:{now // window_seconds}"
        count = await _increment_window(key, window_seconds)
        if count > limit:
            retry_after = max(window_seconds - (now % window_seconds), 1)
            logger.info(
                "ip_rate_limited limit=%s window=%s name=%s retry_after=%s",
                limit, window_seconds, name, retry_after,
            )
            raise HTTPException(
                status_code=429,
                detail=f"{message} Try again in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )

    return dependency


# Auth limits (by IP)
auth_per_minute = ip_rate_limit("auth_min", 12, 60, "Too many sign-in attempts.")
auth_per_hour = ip_rate_limit("auth_hour", 40, 60 * 60, "Too many sign-in attempts this hour.")

# Chat, session, voice, and upload limits (by authenticated user)
chat_per_minute = rate_limit("chat_min", 10, 60, "You're sending messages too fast.")
chat_per_day = rate_limit("chat_day", 150, 24 * 60 * 60, "You've reached today's AI usage limit.")
session_per_hour = rate_limit("session_hour", 10, 60 * 60, "You've started too many sessions.")
recording_per_hour = rate_limit("rec_hour", 20, 60 * 60, "Too many video uploads this hour.")
tts_per_minute = rate_limit("tts_min", 30, 60, "Voice requests are too frequent.")


async def global_ai_per_day() -> None:
    """Enforce a site-wide daily AI budget cap across all users so free-tier keys don't silently burn out."""
    limit = int(settings.global_ai_daily_limit or 0)
    if limit <= 0:
        return
    window_seconds = 24 * 60 * 60
    now = int(time.time())
    key = f"rl:global:ai_day:{now // window_seconds}"
    count = await _increment_window(key, window_seconds)
    if count > limit:
        retry_after = max(window_seconds - (now % window_seconds), 60)
        logger.warning("global_ai_cap_reached limit=%s count=%s", limit, count)
        raise HTTPException(
            status_code=503,
            detail="HireReady has reached today's shared AI usage limit. Please try again tomorrow.",
            headers={"Retry-After": str(retry_after)},
        )
