import asyncio
import base64
import hashlib
import hmac
import logging
import secrets
import time
import uuid
from urllib.parse import urlencode

import httpx
import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import delete, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from db.models import ChatSession, User
from db.session import SessionLocal, get_db
from security import (
    generate_csrf_token,
    is_https_request,
    sign_session_payload,
    verify_google_id_token,
    verify_neon_jwt,
    verify_password,
    verify_session_payload,
)

logger = logging.getLogger("interview_coach.auth")

router = APIRouter(prefix="/auth", tags=["auth"])

SESSION_COOKIE_NAME = "hr_session"
CSRF_COOKIE_NAME = "hr_csrf"
LINK_COOKIE_NAME = "hr_google_link"
OAUTH_COOKIE_NAME = "hr_google_oauth"
SESSION_MAX_AGE = 7 * 24 * 60 * 60
LINK_MAX_AGE = 10 * 60
OAUTH_MAX_AGE = 10 * 60

_revoked_lock = asyncio.Lock()
_revoked_mem: dict[str, int] = {}
_ensured_user_subs: set[str] = set()


async def revoke_jti(jti: str, ttl_seconds: int = SESSION_MAX_AGE) -> None:
    """Record a logged-out session ID (jti) so old cookies cannot be replayed."""
    if not jti:
        return
    from ratelimit import redis_client

    exp = int(time.time()) + max(ttl_seconds, 60)
    if redis_client is not None:
        try:
            await redis_client.setex(f"revoked:{jti}", max(ttl_seconds, 60), "1")
        except Exception as e:
            logger.warning("Redis revocation store failed, using memory fallback: %s", e)
    async with _revoked_lock:
        now = int(time.time())
        if len(_revoked_mem) > 5000:
            for k in [k for k, v in _revoked_mem.items() if v <= now]:
                _revoked_mem.pop(k, None)
        _revoked_mem[jti] = exp


async def is_jti_revoked(jti: str) -> bool:
    """Check whether a session cookie jti was explicitly logged out."""
    if not jti:
        return True
    from ratelimit import redis_client

    if redis_client is not None:
        try:
            if await redis_client.get(f"revoked:{jti}"):
                return True
        except Exception:
            pass
    async with _revoked_lock:
        exp = _revoked_mem.get(jti)
        if exp and exp > int(time.time()):
            return True
    return False


def _origin_for_neon(request: Request) -> str:
    if settings.is_production:
        allowed = settings.parsed_allowed_origins
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="ALLOWED_ORIGINS must be configured in production.",
            )
        origin = request.headers.get("origin", "").strip().rstrip("/")
        if origin and origin in allowed:
            return origin
        return allowed[0]
    origin = request.headers.get("origin", "").strip()
    if origin:
        return origin
    scheme = "https" if is_https_request(request) else "http"
    host = request.headers.get("host") or "localhost:8000"
    return f"{scheme}://{host}"


def set_auth_cookies(
    response: Response,
    request: Request,
    payload: dict,
    csrf_token: str | None = None,
) -> str:
    """Write HttpOnly signed session cookie and readable SameSite CSRF cookie."""
    secure = is_https_request(request)
    signed = sign_session_payload(payload, ttl_seconds=SESSION_MAX_AGE)
    csrf_val = csrf_token or request.cookies.get(CSRF_COOKIE_NAME) or generate_csrf_token()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=signed,
        max_age=SESSION_MAX_AGE,
        httponly=True,
        secure=secure,
        samesite="lax",
        path="/",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_val,
        max_age=SESSION_MAX_AGE,
        httponly=False,
        secure=secure,
        samesite="lax",
        path="/",
    )
    return csrf_val


def clear_auth_cookies(response: Response, request: Request) -> None:
    """Delete session, pending-link, and CSRF cookies."""
    secure = is_https_request(request)
    response.delete_cookie(SESSION_COOKIE_NAME, path="/", secure=secure, samesite="lax")
    response.delete_cookie(CSRF_COOKIE_NAME, path="/", secure=secure, samesite="lax")
    response.delete_cookie(LINK_COOKIE_NAME, path="/", secure=secure, samesite="lax")


def _set_link_cookie(response: Response, request: Request, g_sub: str, email: str, name: str) -> None:
    signed = sign_session_payload(
        {
            "sub": str(uuid.uuid4()),
            "purpose": "google_link",
            "google_sub": g_sub,
            "email": email,
            "name": name,
        },
        ttl_seconds=LINK_MAX_AGE,
    )
    response.set_cookie(
        key=LINK_COOKIE_NAME,
        value=signed,
        max_age=LINK_MAX_AGE,
        httponly=True,
        secure=is_https_request(request),
        samesite="lax",
        path="/",
    )


def _clear_link_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(LINK_COOKIE_NAME, path="/", secure=is_https_request(request), samesite="lax")


def _google_claims_dict(sub: str, email: str, name: str | None) -> dict:
    return {
        "sub": str(sub),
        "email": email,
        "name": name or (email.split("@")[0] if email else "Account"),
        "emailVerified": True,
        "role": "authenticated",
        "provider": "google",
    }


def _ensure_csrf_cookie(response: Response, request: Request) -> None:
    if not request.cookies.get(CSRF_COOKIE_NAME):
        response.set_cookie(
            key=CSRF_COOKIE_NAME,
            value=generate_csrf_token(),
            max_age=SESSION_MAX_AGE,
            httponly=False,
            secure=is_https_request(request),
            samesite="lax",
            path="/",
        )


async def _fetch_neon_jwt(
    neon_session_token: str,
    origin: str,
    neon_cookies: dict[str, str] | None = None,
) -> str | None:
    """Exchange a Neon Auth session token/cookie for a fresh EdDSA JWT."""
    base = settings.neon_auth_base_url
    headers = {"Origin": origin}
    if neon_session_token:
        headers["Authorization"] = f"Bearer {neon_session_token}"
    async with httpx.AsyncClient(timeout=15.0, cookies=neon_cookies or {}) as client:
        res = await client.get(f"{base}/token", headers=headers)
    if res.status_code != 200:
        logger.warning("Neon /token failed with status=%s", res.status_code)
        return None
    return (res.json() or {}).get("token")


async def _neon_auth_flow(path: str, origin: str, json_body: dict) -> tuple[httpx.Response, str | None, str | None, dict[str, str]]:
    """Call Neon Auth login/signup and exchange for the EdDSA JWT inside one cookie-preserving client."""
    base = settings.neon_auth_base_url
    async with httpx.AsyncClient(timeout=15.0) as client:
        res = await client.post(
            f"{base}{path}",
            headers={"Content-Type": "application/json", "Origin": origin},
            json=json_body,
        )
        if res.status_code >= 400:
            return res, None, None, {}
        data = res.json() or {}
        neon_tok = data.get("token") or ""
        cookies_dict = {k: v for k, v in client.cookies.items()}
        jwt_tok = res.headers.get("set-auth-jwt")
        if not jwt_tok:
            tok_headers = {"Origin": origin}
            if neon_tok:
                tok_headers["Authorization"] = f"Bearer {neon_tok}"
            tok_res = await client.get(f"{base}/token", headers=tok_headers)
            if tok_res.status_code == 200:
                jwt_tok = (tok_res.json() or {}).get("token")
            else:
                logger.warning("Neon /token after %s failed with status=%s", path, tok_res.status_code)
        return res, neon_tok or None, jwt_tok, cookies_dict


async def _post_neon_auth_json(
    path: str,
    origin: str,
    json_body: dict,
    neon_token: str = "",
    neon_cookies: dict[str, str] | None = None,
) -> tuple[httpx.Response, dict[str, str]]:
    """Send a JSON POST to Neon Auth and return (response, response cookies)."""
    base = settings.neon_auth_base_url
    headers = {"Content-Type": "application/json", "Origin": origin}
    if neon_token:
        headers["Authorization"] = f"Bearer {neon_token}"
    async with httpx.AsyncClient(timeout=15.0, cookies=neon_cookies or {}) as client:
        res = await client.post(f"{base}{path}", headers=headers, json=json_body)
        return res, {k: v for k, v in client.cookies.items()}


async def current_user(
    request: Request,
    response: Response,
    authorization: str | None = Header(default=None),
) -> dict:
    """Authenticate caller from HttpOnly signed session cookie (or optional Bearer JWT).

    Transparently refreshes Neon Auth's 15-minute JWT using the stored Neon session
    token inside the HttpOnly cookie so tokens never touch browser JS or localStorage.
    """
    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_val:
        payload = verify_session_payload(cookie_val)
        if not payload:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired session")
        if await is_jti_revoked(str(payload.get("jti", ""))):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session has been signed out")

        if payload.get("provider") == "google":
            sub = str(payload["sub"])
            claims = _google_claims_dict(sub, str(payload.get("email") or ""), payload.get("name"))
            request.state.user_id = sub
            structlog.contextvars.bind_contextvars(user_id=sub)
            return claims

        jwt_tok = payload.get("jwt")
        claims = await asyncio.to_thread(verify_neon_jwt, jwt_tok) if jwt_tok else None
        now = int(time.time())
        if not claims or int(claims.get("exp", 0)) <= now + 45:
            neon_tok = payload.get("neon_token") or ""
            neon_cookies = payload.get("neon_cookies") or {}
            if neon_tok or neon_cookies:
                new_jwt = await _fetch_neon_jwt(neon_tok, _origin_for_neon(request), neon_cookies)
                new_claims = await asyncio.to_thread(verify_neon_jwt, new_jwt) if new_jwt else None
                if new_claims:
                    claims = new_claims
                    updated = {
                        "jti": payload["jti"],
                        "sub": str(claims["sub"]),
                        "email": claims.get("email"),
                        "name": claims.get("name"),
                        "neon_token": neon_tok,
                        "neon_cookies": neon_cookies,
                        "jwt": new_jwt,
                        "exp": payload["exp"],
                    }
                    set_auth_cookies(response, request, updated)

        if not claims:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session expired. Please sign in again.")

        sub = str(claims["sub"])
        request.state.user_id = sub
        structlog.contextvars.bind_contextvars(user_id=sub)
        return claims

    if authorization and authorization.lower().startswith("bearer "):
        bearer_tok = authorization.split(" ", 1)[1].strip()
        claims = await asyncio.to_thread(verify_neon_jwt, bearer_tok)
        if claims:
            sub = str(claims["sub"])
            request.state.user_id = sub
            structlog.contextvars.bind_contextvars(user_id=sub)
            return claims

    raise HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "Authentication required",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def ensure_user_record(db: AsyncSession, claims: dict) -> uuid.UUID:
    """Ensure a local users row exists for the Neon Auth sub UUID (FK target for sessions)."""
    user_id = uuid.UUID(str(claims["sub"]))
    email = str(claims.get("email") or f"{user_id}@neon-auth.local").lower()
    stmt = (
        pg_insert(User)
        .values(id=user_id, email=email, password_hash=None)
        .on_conflict_do_update(
            index_elements=[User.id],
            set_={"email": email},
        )
    )
    await db.execute(stmt)
    await db.commit()
    if len(_ensured_user_subs) > 5000:
        _ensured_user_subs.clear()
    _ensured_user_subs.add(str(user_id))
    return user_id


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class SignupIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class GoogleLoginIn(BaseModel):
    credential: str = Field(..., min_length=20, max_length=4096)


class GoogleLinkIn(BaseModel):
    password: str = Field(..., min_length=1, max_length=128)


class CheckEmailIn(BaseModel):
    email: EmailStr


class PasswordResetRequestIn(BaseModel):
    email: EmailStr


class PasswordResetVerifyIn(BaseModel):
    email: EmailStr
    otp: str = Field(..., min_length=4, max_length=12)


class PasswordResetConfirmIn(BaseModel):
    email: EmailStr
    otp: str = Field(..., min_length=4, max_length=12)
    new_password: str = Field(..., min_length=8, max_length=128)


class EmailVerifyConfirmIn(BaseModel):
    otp: str = Field(..., min_length=4, max_length=12)


async def _has_neon_password_account(db: AsyncSession, email: str) -> str | None:
    """Return Neon Auth user ID if email already owns a password credential account."""
    try:
        async with db.begin_nested():
            res = await db.execute(
                text(
                    'SELECT u.id::text FROM neon_auth."user" u '
                    'JOIN neon_auth."account" a ON a."userId" = u.id '
                    "WHERE LOWER(u.email) = :email "
                    "AND a.\"providerId\" = 'credential' "
                    "AND a.password IS NOT NULL LIMIT 1"
                ),
                {"email": email.strip().lower()},
            )
            row = res.first()
            return str(row[0]) if row else None
    except Exception:
        return None


def _safe_user_dict(claims: dict) -> dict:
    return {
        "id": str(claims["sub"]),
        "sub": str(claims["sub"]),
        "email": claims.get("email"),
        "name": claims.get("name"),
        "emailVerified": claims.get("emailVerified"),
        "role": claims.get("role"),
    }


def _extract_neon_error(res: httpx.Response, fallback: str) -> str:
    try:
        body = res.json() or {}
        if isinstance(body.get("message"), str) and body["message"].strip():
            return body["message"].strip()
        if isinstance(body.get("error"), str) and body["error"].strip():
            return body["error"].strip()
    except Exception:
        pass
    return fallback


def _friendly_otp_error(res: httpx.Response, fallback: str) -> str:
    msg = _extract_neon_error(res, fallback)
    low = msg.lower()
    if "too many" in low or "rate limit" in low:
        return "Too many attempts. Ask for a new code and try again."
    if "otp" in low or "expired" in low or "invalid code" in low or "invalid verification" in low:
        return "That code is wrong or expired. Ask for a new code and try again."
    if "password" in low and ("short" in low or "8" in low or "min" in low):
        return "Password must be at least 8 characters."
    return msg


from ratelimit import auth_per_hour, auth_per_minute


@router.get("/config")
async def auth_config(request: Request, response: Response):
    """Expose public auth configuration and ensure a CSRF cookie exists before login."""
    _ensure_csrf_cookie(response, request)
    return {
        "neon_auth_url": settings.neon_auth_base_url,
        "google_client_id": settings.google_client_id.strip(),
        "google_configured": bool(settings.google_client_id.strip() and settings.google_client_secret.strip()),
        "cookie_auth": True,
    }


@router.post("/check-email")
async def check_email_status(
    body: CheckEmailIn,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
    db: AsyncSession = Depends(get_db),
):
    """Determine whether an email already has an account so UI routes to login or signup."""
    email = str(body.email).strip().lower()
    row = (await db.execute(select(User.id, User.password_hash).where(func.lower(User.email) == email))).first()
    neon_pwd_uid = await _has_neon_password_account(db, email)

    if row is None and neon_pwd_uid is None:
        return {"exists": False, "has_password": False}

    has_password = bool((row and row[1]) or neon_pwd_uid)
    if not has_password and row is not None:
        # User exists in public.users with no Neon credential: check if Google-only account.
        try:
            async with db.begin_nested():
                g_sub = await db.scalar(select(User.google_sub).where(User.id == row[0]))
                has_password = not bool(g_sub)
        except Exception:
            has_password = True
    return {"exists": True, "has_password": has_password}


@router.post("/login")
async def login_with_password(
    body: LoginIn,
    request: Request,
    response: Response,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
    db: AsyncSession = Depends(get_db),
):
    """Authenticate an existing or new email/password account via Neon Auth and set HttpOnly cookie."""
    origin = _origin_for_neon(request)
    try:
        res, neon_tok, jwt_tok, neon_cookies = await _neon_auth_flow(
            "/sign-in/email",
            origin,
            {"email": str(body.email).strip().lower(), "password": body.password},
        )
    except Exception:
        raise HTTPException(status_code=503, detail="Sign-in service is unavailable right now.")

    if res.status_code >= 400:
        raise HTTPException(status_code=401, detail=_extract_neon_error(res, "Incorrect email or password."))

    if not neon_tok and not neon_cookies:
        raise HTTPException(status_code=502, detail="Sign-in failed to return a session.")

    claims = await asyncio.to_thread(verify_neon_jwt, jwt_tok) if jwt_tok else None
    if not claims:
        raise HTTPException(status_code=502, detail="Could not verify access token.")

    await ensure_user_record(db, claims)
    set_auth_cookies(
        response,
        request,
        {
            "sub": str(claims["sub"]),
            "email": claims.get("email"),
            "name": claims.get("name"),
            "neon_token": neon_tok or "",
            "neon_cookies": neon_cookies,
            "jwt": jwt_tok,
        },
    )
    return {"user": _safe_user_dict(claims)}


@router.post("/signup")
async def signup_with_password(
    body: SignupIn,
    request: Request,
    response: Response,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
    db: AsyncSession = Depends(get_db),
):
    """Register a new email/password account via Neon Auth and set an HttpOnly session cookie."""
    clean_name = body.name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Please enter your name.")

    origin = _origin_for_neon(request)
    try:
        res, neon_tok, jwt_tok, neon_cookies = await _neon_auth_flow(
            "/sign-up/email",
            origin,
            {
                "name": clean_name,
                "email": str(body.email).strip().lower(),
                "password": body.password,
            },
        )
    except Exception:
        raise HTTPException(status_code=503, detail="Sign-up service is unavailable right now.")

    if res.status_code >= 400:
        raise HTTPException(status_code=400, detail=_extract_neon_error(res, "Could not create account."))

    if not neon_tok and not neon_cookies:
        raise HTTPException(status_code=502, detail="Sign-up failed to return a session.")

    claims = await asyncio.to_thread(verify_neon_jwt, jwt_tok) if jwt_tok else None
    if not claims:
        raise HTTPException(status_code=502, detail="Could not verify access token.")

    await ensure_user_record(db, claims)
    set_auth_cookies(
        response,
        request,
        {
            "sub": str(claims["sub"]),
            "email": claims.get("email"),
            "name": claims.get("name"),
            "neon_token": neon_tok or "",
            "neon_cookies": neon_cookies,
            "jwt": jwt_tok,
        },
    )
    return {"user": _safe_user_dict(claims)}


def _google_redirect_uri(request: Request) -> str:
    configured = settings.google_redirect_uri.strip()
    if settings.is_production:
        if not configured:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="GOOGLE_REDIRECT_URI must be configured in production.",
            )
        return configured
    if configured:
        return configured
    scheme = "https" if is_https_request(request) else "http"
    host = request.headers.get("host") or "localhost:8000"
    return f"{scheme}://{host}/auth/google/callback"


def _set_oauth_cookie(response: Response, request: Request, state: str, nonce: str, verifier: str, redirect_uri: str) -> None:
    signed = sign_session_payload(
        {
            "sub": str(uuid.uuid4()),
            "purpose": "google_oauth",
            "state": state,
            "nonce": nonce,
            "verifier": verifier,
            "redirect_uri": redirect_uri,
        },
        ttl_seconds=OAUTH_MAX_AGE,
    )
    response.set_cookie(
        key=OAUTH_COOKIE_NAME,
        value=signed,
        max_age=OAUTH_MAX_AGE,
        httponly=True,
        secure=is_https_request(request),
        samesite="lax",
        path="/",
    )


def _clear_oauth_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(OAUTH_COOKIE_NAME, path="/", secure=is_https_request(request), samesite="lax")


async def _complete_google_login(
    db: AsyncSession,
    request: Request,
    response: Response,
    g_claims: dict,
) -> dict:
    """Shared handler: sign in existing google_sub user, request password linking if email exists, or create new user."""
    g_sub = str(g_claims["sub"])
    email = str(g_claims["email"]).strip().lower()
    g_name = str(g_claims.get("name") or email.split("@")[0]).strip()[:120]

    user_row = await db.scalar(select(User).where(User.google_sub == g_sub))
    if user_row is not None:
        if g_name and not user_row.display_name:
            user_row.display_name = g_name
            await db.commit()
        claims = _google_claims_dict(str(user_row.id), user_row.email, user_row.display_name or g_name)
        set_auth_cookies(response, request, claims)
        return {"user": _safe_user_dict(claims)}

    email_user = await db.scalar(select(User).where(func.lower(User.email) == email))
    neon_pwd_uid = await _has_neon_password_account(db, email)
    if email_user is not None or neon_pwd_uid is not None:
        _set_link_cookie(response, request, g_sub, email, g_name)
        return {
            "link_required": True,
            "email": email,
            "message": "An account with this email already exists. Enter its password to link Google Sign-In.",
        }

    new_user = User(
        id=uuid.uuid4(),
        email=email,
        password_hash=None,
        google_sub=g_sub,
        display_name=g_name,
    )
    db.add(new_user)
    await db.commit()

    claims = _google_claims_dict(str(new_user.id), new_user.email, new_user.display_name)
    set_auth_cookies(response, request, claims)
    return {"user": _safe_user_dict(claims)}


@router.get("/google/start")
async def start_google_oauth(
    request: Request,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
):
    """Begin Google OAuth 2.0 Authorization Code flow with state and PKCE (S256)."""
    client_id = settings.google_client_id.strip()
    client_secret = settings.google_client_secret.strip()
    if not client_id or not client_secret:
        return RedirectResponse("/?google_error=not_configured", status_code=302)

    oauth_state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    redirect_uri = _google_redirect_uri(request)

    params = urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": oauth_state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "prompt": "select_account",
    })
    redir = RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{params}", status_code=302)
    _set_oauth_cookie(redir, request, oauth_state, nonce, code_verifier, redirect_uri)
    return redir


@router.get("/google/callback")
async def google_oauth_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
    db: AsyncSession = Depends(get_db),
):
    """Handle Google OAuth callback, verify state + PKCE + ID token, and issue session cookie."""
    def _fail_redirect(err_code: str) -> RedirectResponse:
        r = RedirectResponse(f"/?google_error={err_code}", status_code=302)
        _clear_oauth_cookie(r, request)
        return r

    if error:
        return _fail_redirect("cancelled")

    pending = verify_session_payload(request.cookies.get(OAUTH_COOKIE_NAME))
    if (
        not pending
        or pending.get("purpose") != "google_oauth"
        or not code
        or not state
        or not hmac.compare_digest(str(pending.get("state") or ""), state)
    ):
        return _fail_redirect("invalid_state")

    client_id = settings.google_client_id.strip()
    client_secret = settings.google_client_secret.strip()
    if not client_id or not client_secret:
        return _fail_redirect("not_configured")

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            token_res = await client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "code": code,
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": pending["redirect_uri"],
                    "grant_type": "authorization_code",
                    "code_verifier": pending["verifier"],
                },
            )
    except Exception:
        return _fail_redirect("verify_failed")

    if token_res.status_code != 200:
        logger.warning("Google OAuth token exchange failed with status=%s", token_res.status_code)
        return _fail_redirect("verify_failed")

    id_token_str = str((token_res.json() or {}).get("id_token") or "")
    g_claims = await asyncio.to_thread(verify_google_id_token, id_token_str)
    if not g_claims or not hmac.compare_digest(str(g_claims.get("nonce") or ""), str(pending.get("nonce") or "")):
        return _fail_redirect("verify_failed")

    target_redir = RedirectResponse("/", status_code=302)
    try:
        result = await _complete_google_login(db, request, target_redir, g_claims)
    except ProgrammingError:
        await db.rollback()
        return _fail_redirect("db_migration")

    if result.get("link_required"):
        target_redir.headers["location"] = "/?google_link=1"
    _clear_oauth_cookie(target_redir, request)
    return target_redir


@router.get("/google/pending")
async def google_pending_link(request: Request):
    """Return pending email for Google-to-password linking from the signed HttpOnly cookie."""
    pending = verify_session_payload(request.cookies.get(LINK_COOKIE_NAME))
    if not pending or pending.get("purpose") != "google_link":
        return {"pending": False}
    return {"pending": True, "email": pending.get("email")}


@router.post("/google")
async def login_with_google(
    body: GoogleLoginIn,
    request: Request,
    response: Response,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
    db: AsyncSession = Depends(get_db),
):
    """Verify a Google ID token, sign in by Google sub, or require password to link an existing email."""
    if not settings.google_client_id.strip():
        raise HTTPException(status_code=503, detail="Google Sign-In is not configured.")

    g_claims = await asyncio.to_thread(verify_google_id_token, body.credential)
    if not g_claims:
        raise HTTPException(status_code=401, detail="Could not verify Google account.")

    try:
        return await _complete_google_login(db, request, response, g_claims)
    except ProgrammingError:
        await db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Database migration is pending before Google Sign-In can be used.",
        )


@router.post("/google/link")
async def link_google_with_password(
    body: GoogleLinkIn,
    request: Request,
    response: Response,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
    db: AsyncSession = Depends(get_db),
):
    """Link a verified pending Google sub to an existing email account after password verification."""
    pending = verify_session_payload(request.cookies.get(LINK_COOKIE_NAME))
    if not pending or pending.get("purpose") != "google_link":
        raise HTTPException(
            status_code=401,
            detail="Google sign-in confirmation expired. Please click Continue with Google again.",
        )

    g_sub = str(pending.get("google_sub") or "")
    email = str(pending.get("email") or "").strip().lower()
    g_name = str(pending.get("name") or email.split("@")[0]).strip()[:120]
    if not g_sub or not email:
        raise HTTPException(status_code=401, detail="Invalid Google link state.")

    try:
        user_row = await db.scalar(select(User).where(func.lower(User.email) == email))
    except ProgrammingError:
        await db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Database migration is pending before Google Sign-In can be used.",
        )

    verified_user_id: uuid.UUID | None = None
    if user_row is not None and user_row.password_hash:
        if await asyncio.to_thread(verify_password, body.password, user_row.password_hash):
            verified_user_id = user_row.id
    elif verified_user_id is None:
        origin = _origin_for_neon(request)
        try:
            res, neon_tok, jwt_tok, neon_cookies = await _neon_auth_flow(
                "/sign-in/email",
                origin,
                {"email": email, "password": body.password},
            )
        except Exception:
            raise HTTPException(status_code=503, detail="Sign-in service is unavailable right now.")
        if res.status_code < 400 and (neon_tok or neon_cookies) and jwt_tok:
            neon_claims = await asyncio.to_thread(verify_neon_jwt, jwt_tok)
            if neon_claims:
                verified_user_id = await ensure_user_record(db, neon_claims)
                user_row = await db.scalar(select(User).where(User.id == verified_user_id))

    if verified_user_id is None or user_row is None:
        raise HTTPException(status_code=401, detail="Incorrect password. Google account was not linked.")

    conflict_uid = await db.scalar(select(User.id).where(User.google_sub == g_sub))
    if conflict_uid is not None and conflict_uid != user_row.id:
        raise HTTPException(status_code=409, detail="This Google account is already linked to another user.")

    user_row.google_sub = g_sub
    if g_name and not user_row.display_name:
        user_row.display_name = g_name
    await db.commit()

    _clear_link_cookie(response, request)
    claims = _google_claims_dict(str(user_row.id), user_row.email, user_row.display_name or g_name)
    set_auth_cookies(response, request, claims)
    return {"linked": True, "user": _safe_user_dict(claims)}


@router.post("/logout")
async def logout(request: Request, response: Response):
    """Revoke the server session token, sign out upstream, and clear auth cookies."""
    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    payload = verify_session_payload(cookie_val) if cookie_val else None
    if payload:
        remaining = max(60, int(payload.get("exp", 0)) - int(time.time()))
        await revoke_jti(str(payload.get("jti", "")), remaining)
        neon_tok = payload.get("neon_token") or ""
        neon_cookies = payload.get("neon_cookies") or {}
        if neon_tok or neon_cookies:
            try:
                headers = {"Origin": _origin_for_neon(request)}
                if neon_tok:
                    headers["Authorization"] = f"Bearer {neon_tok}"
                async with httpx.AsyncClient(timeout=8.0, cookies=neon_cookies) as client:
                    await client.post(
                        f"{settings.neon_auth_base_url}/sign-out",
                        headers=headers,
                    )
            except Exception:
                pass
    clear_auth_cookies(response, request)
    return {"status": "ok"}


@router.delete("/account")
async def delete_account(
    request: Request,
    response: Response,
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    """Permanently delete HireReady data, checkpoints, and Neon Auth login."""
    uid = uuid.UUID(str(user["sub"]))
    user_email = str(user.get("email") or "").strip().lower()
    session_ids = [
        str(sid)
        for sid in await db.scalars(select(ChatSession.id).where(ChatSession.user_id == uid))
    ]

    import main as app_main

    try:
        if session_ids:
            await asyncio.to_thread(app_main.delete_threads_checkpoints_strict, session_ids)

        has_neon_auth = await db.scalar(text("SELECT to_regclass('neon_auth.\"user\"')"))
        if has_neon_auth is not None:
            if user_email:
                await db.execute(
                    text('DELETE FROM neon_auth."user" WHERE id = :uid OR LOWER(email) = :email'),
                    {"uid": uid, "email": user_email},
                )
            else:
                await db.execute(
                    text('DELETE FROM neon_auth."user" WHERE id = :uid'),
                    {"uid": uid},
                )

        await db.execute(delete(User).where(User.id == uid))
        await db.commit()
    except Exception as exc:
        await db.rollback()
        logger.exception("Account deletion failed for user=%s: %s", uid, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not completely delete your account right now. Please try again or email solankikrishn965@gmail.com.",
        )

    _ensured_user_subs.discard(str(uid))

    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    payload = verify_session_payload(cookie_val) if cookie_val else None
    if payload:
        remaining = max(60, int(payload.get("exp", 0)) - int(time.time()))
        await revoke_jti(str(payload.get("jti", "")), remaining)

    clear_auth_cookies(response, request)
    return {"status": "ok"}


@router.get("/me")
async def me(
    request: Request,
    response: Response,
    user: dict = Depends(current_user),
):
    sub_str = str(user["sub"])
    if sub_str not in _ensured_user_subs:
        async with SessionLocal() as db:
            await ensure_user_record(db, user)
    _ensure_csrf_cookie(response, request)
    return _safe_user_dict(user)


@router.post("/password-reset/request")
async def request_password_reset_otp(
    body: PasswordResetRequestIn,
    request: Request,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
):
    """Request a 6-digit password reset code via Neon Auth (generic response avoids email enumeration)."""
    email = str(body.email).strip().lower()
    origin = _origin_for_neon(request)
    try:
        res, _ = await _post_neon_auth_json("/email-otp/request-password-reset", origin, {"email": email})
        if res.status_code == 404:
            res, _ = await _post_neon_auth_json("/forget-password/email-otp", origin, {"email": email})
    except Exception:
        raise HTTPException(status_code=503, detail="Password reset service is unavailable right now.")

    if res.status_code == 429:
        raise HTTPException(status_code=429, detail="Too many reset requests. Please wait a minute.")
    if res.status_code >= 500:
        raise HTTPException(status_code=503, detail="Password reset service is unavailable right now.")

    return {
        "status": "ok",
        "message": "If an account uses that email, we sent a 6-digit reset code.",
    }


@router.post("/password-reset/verify")
async def verify_password_reset_otp(
    body: PasswordResetVerifyIn,
    request: Request,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
):
    """Check whether a password-reset OTP is valid before submitting a new password."""
    email = str(body.email).strip().lower()
    otp = body.otp.strip()
    origin = _origin_for_neon(request)
    try:
        res, _ = await _post_neon_auth_json(
            "/email-otp/check-verification-otp",
            origin,
            {"email": email, "type": "forget-password", "otp": otp},
        )
    except Exception:
        raise HTTPException(status_code=503, detail="Password reset service is unavailable right now.")

    if res.status_code >= 500:
        raise HTTPException(status_code=503, detail="Password reset service is unavailable right now.")
    if res.status_code >= 400:
        raise HTTPException(status_code=400, detail=_friendly_otp_error(res, "That code is wrong or expired."))
    return {"valid": True}


@router.post("/password-reset/confirm")
async def confirm_password_reset_otp(
    body: PasswordResetConfirmIn,
    request: Request,
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
    db: AsyncSession = Depends(get_db),
):
    """Reset the user's Neon Auth password with a verified 6-digit OTP."""
    email = str(body.email).strip().lower()
    otp = body.otp.strip()
    origin = _origin_for_neon(request)
    try:
        res, _ = await _post_neon_auth_json(
            "/email-otp/reset-password",
            origin,
            {"email": email, "otp": otp, "password": body.new_password},
        )
    except Exception:
        raise HTTPException(status_code=503, detail="Password reset service is unavailable right now.")

    if res.status_code >= 500:
        raise HTTPException(status_code=503, detail="Password reset service is unavailable right now.")
    if res.status_code >= 400:
        raise HTTPException(
            status_code=400,
            detail=_friendly_otp_error(res, "Could not reset password. Check the code and try again."),
        )

    # Clear any legacy local password hash so old credentials cannot be used for Google linking.
    user_row = await db.scalar(select(User).where(func.lower(User.email) == email))
    if user_row is not None and user_row.password_hash is not None:
        user_row.password_hash = None
        await db.commit()

    return {"status": "ok", "message": "Password updated. You can log in now."}


@router.post("/verify-email/send")
async def send_email_verification_otp(
    request: Request,
    user: dict = Depends(current_user),
    _rl_min: None = Depends(auth_per_minute),
    _rl_hr: None = Depends(auth_per_hour),
):
    """Send a 6-digit email verification code for the signed-in user (non-blocking)."""
    if user.get("emailVerified"):
        return {"status": "already_verified", "message": "Your email is already verified."}

    email = str(user.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="No email address is linked to this account.")

    origin = _origin_for_neon(request)
    try:
        res, _ = await _post_neon_auth_json(
            "/email-otp/send-verification-otp",
            origin,
            {"email": email, "type": "email-verification"},
        )
    except Exception:
        raise HTTPException(status_code=503, detail="Verification service is unavailable right now.")

    if res.status_code >= 500:
        raise HTTPException(status_code=503, detail="Verification service is unavailable right now.")
    if res.status_code >= 400:
        raise HTTPException(
            status_code=400,
            detail=_friendly_otp_error(res, "Could not send verification code right now."),
        )
    return {
        "status": "sent",
        "email": email,
        "message": f"We sent a 6-digit code to {email}.",
    }


@router.post("/verify-email/confirm")
async def confirm_email_verification_otp(
    body: EmailVerifyConfirmIn,
    request: Request,
    response: Response,
    user: dict = Depends(current_user),
    _rl_min: None = Depends(auth_per_minute),
):
    """Confirm email verification OTP and refresh the HttpOnly session JWT."""
    if user.get("emailVerified"):
        return {"status": "verified", "user": _safe_user_dict(user)}

    email = str(user.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(status_code=400, detail="No email address is linked to this account.")

    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    payload = verify_session_payload(cookie_val) if cookie_val else None
    neon_tok = (payload or {}).get("neon_token") or ""
    neon_cookies = dict((payload or {}).get("neon_cookies") or {})
    origin = _origin_for_neon(request)

    try:
        res, resp_cookies = await _post_neon_auth_json(
            "/email-otp/verify-email",
            origin,
            {"email": email, "otp": body.otp.strip()},
            neon_token=neon_tok,
            neon_cookies=neon_cookies,
        )
    except Exception:
        raise HTTPException(status_code=503, detail="Verification service is unavailable right now.")

    if res.status_code >= 500:
        raise HTTPException(status_code=503, detail="Verification service is unavailable right now.")
    if res.status_code >= 400:
        raise HTTPException(
            status_code=400,
            detail=_friendly_otp_error(res, "That code is wrong or expired. Ask for a new one."),
        )

    merged_cookies = {**neon_cookies, **resp_cookies}
    new_jwt = res.headers.get("set-auth-jwt")
    if not new_jwt and (neon_tok or merged_cookies):
        try:
            new_jwt = await _fetch_neon_jwt(neon_tok, origin, merged_cookies)
        except Exception:
            new_jwt = None
    new_claims = await asyncio.to_thread(verify_neon_jwt, new_jwt) if new_jwt else None

    if payload is not None and (new_claims or resp_cookies):
        updated = {
            "jti": payload.get("jti") or uuid.uuid4().hex,
            "sub": str((new_claims or user)["sub"]),
            "email": (new_claims or user).get("email"),
            "name": (new_claims or user).get("name"),
            "neon_token": neon_tok,
            "neon_cookies": merged_cookies,
            "jwt": new_jwt or payload.get("jwt"),
            "exp": payload.get("exp"),
        }
        set_auth_cookies(response, request, updated)

    verified_claims = dict(new_claims or user)
    verified_claims["emailVerified"] = True
    return {"status": "verified", "user": _safe_user_dict(verified_claims)}
