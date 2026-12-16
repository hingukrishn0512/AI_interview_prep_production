import asyncio
import uuid

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from db.models import User
from db.session import get_db
from security import verify_neon_jwt

router = APIRouter(prefix="/auth", tags=["auth"])
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/me")


async def current_user(
    request: Request,
    token: str = Depends(oauth2_scheme),
) -> dict:
    """Verify Neon Auth EdDSA JWT and return its validated claims (sub = user UUID)."""
    claims = await asyncio.to_thread(verify_neon_jwt, token)
    if not claims:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    sub = str(claims["sub"])
    request.state.user_id = sub
    structlog.contextvars.bind_contextvars(user_id=sub)
    return claims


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
    return user_id


@router.get("/config")
async def auth_config():
    """Expose public Neon Auth base URL from environment to the frontend."""
    return {"neon_auth_url": settings.neon_auth_base_url}


@router.get("/me")
async def me(
    user: dict = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    await ensure_user_record(db, user)
    return {
        "id": user["sub"],
        "sub": user["sub"],
        "email": user.get("email"),
        "name": user.get("name"),
        "emailVerified": user.get("emailVerified"),
        "role": user.get("role"),
    }
