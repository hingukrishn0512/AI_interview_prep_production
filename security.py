import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
import uuid
from functools import lru_cache

try:
    import bcrypt
except ImportError:
    bcrypt = None
import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, InvalidHashError
from fastapi import Request
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from jwt import PyJWKClient

from config import settings

ALGORITHM = "EdDSA"
_argon2_hasher = PasswordHasher()
_sec_logger = logging.getLogger("interview_coach.security")


@lru_cache(maxsize=1)
def _get_jwk_client() -> PyJWKClient:
    return PyJWKClient(settings.effective_neon_auth_jwks_url, cache_keys=True, lifespan=3600)


def verify_neon_jwt(token: str) -> dict | None:
    """Verify a Neon Auth EdDSA JWT against the branch JWKS endpoint.

    Validates signature (EdDSA / kid), iss, aud, exp, and that sub is a valid UUID.
    Returns decoded claims dict on success, or None if invalid/expired.
    """
    try:
        signing_key = _get_jwk_client().get_signing_key_from_jwt(token)
        issuer = settings.neon_auth_issuer
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=[ALGORITHM],
            issuer=issuer,
            audience=issuer,
            leeway=30,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
        uuid.UUID(claims["sub"])
        return claims
    except (jwt.PyJWTError, KeyError, ValueError) as exc:
        _sec_logger.warning("verify_neon_jwt failed: %s", type(exc).__name__)
        return None


@lru_cache(maxsize=1)
def _get_google_request() -> google_requests.Request:
    return google_requests.Request()


def verify_google_id_token(token: str) -> dict | None:
    """Verify a Google Identity Services ID token (signature, aud, iss, exp, verified email)."""
    client_id = settings.google_client_id.strip()
    if not token or not client_id:
        return None
    try:
        claims = google_id_token.verify_oauth2_token(
            token,
            _get_google_request(),
            audience=client_id,
        )
        if claims.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
            return None
        if claims.get("email_verified") is not True:
            return None
        if not claims.get("sub") or not claims.get("email"):
            return None
        return claims
    except Exception as exc:
        _sec_logger.warning("verify_google_id_token failed: %s", type(exc).__name__)
        return None


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _argon2_hasher.hash(password)


def verify_password(password: str, stored_hash: str | None) -> bool:
    """Verify a password against an Argon2id or bcrypt hash safely."""
    if not password or not stored_hash:
        return False
    if stored_hash.startswith("$argon2"):
        try:
            return _argon2_hasher.verify(stored_hash, password)
        except (VerifyMismatchError, InvalidHashError):
            return False
    if stored_hash.startswith("$2") and bcrypt is not None:
        try:
            return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
        except ValueError:
            return False
    return False


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + pad)


def sign_session_payload(payload: dict, ttl_seconds: int = 7 * 24 * 60 * 60) -> str:
    """Create an HMAC-SHA256 signed session cookie token with expiry and jti."""
    now = int(time.time())
    body = {
        **payload,
        "jti": payload.get("jti") or uuid.uuid4().hex,
        "iat": payload.get("iat") or now,
        "exp": payload.get("exp") or (now + ttl_seconds),
    }
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    encoded = _b64u_encode(raw)
    sig = hmac.new(
        settings.effective_app_secret.encode("utf-8"),
        encoded.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{encoded}.{_b64u_encode(sig)}"


def verify_session_payload(cookie_value: str | None) -> dict | None:
    """Verify HMAC signature and expiry of a session cookie value."""
    if not cookie_value or "." not in cookie_value:
        return None
    try:
        encoded, sig_b64 = cookie_value.split(".", 1)
        expected_sig = hmac.new(
            settings.effective_app_secret.encode("utf-8"),
            encoded.encode("ascii"),
            hashlib.sha256,
        ).digest()
        provided_sig = _b64u_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        payload = json.loads(_b64u_decode(encoded).decode("utf-8"))
        if not isinstance(payload, dict):
            return None
        exp = int(payload.get("exp", 0))
        if exp <= int(time.time()):
            return None
        uuid.UUID(str(payload["sub"]))
        if not payload.get("jti"):
            return None
        return payload
    except Exception:
        return None


def generate_csrf_token() -> str:
    """Generate an unpredictable random CSRF token."""
    return secrets.token_urlsafe(32)


def is_https_request(request: Request) -> bool:
    """Return True when incoming request is HTTPS (direct, proxy, or production)."""
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or proto == "https" or settings.is_production


def wrap_untrusted_text(tag: str, text: str, max_chars: int = 15000) -> str:
    """Bracket untrusted candidate text and neutralize fake closing boundary tags."""
    safe_tag = re.sub(r"[^a-zA-Z0-9_]", "_", tag)
    cleaned = str(text or "")[:max_chars]
    # Prevent prompt injection attempts from closing our data boundary early.
    cleaned = re.sub(
        rf"<\s*/?\s*{re.escape(safe_tag)}\s*>",
        lambda m: m.group(0).replace("<", "[").replace(">", "]"),
        cleaned,
        flags=re.IGNORECASE,
    )
    return f"<{safe_tag}>\n{cleaned}\n</{safe_tag}>"
