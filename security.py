import uuid
from functools import lru_cache

import jwt
from jwt import PyJWKClient

from config import settings

ALGORITHM = "EdDSA"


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
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
        uuid.UUID(claims["sub"])
        return claims
    except (jwt.PyJWTError, KeyError, ValueError):
        return None
