import logging
import secrets
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from pydantic_settings import BaseSettings, SettingsConfigDict

_CLOUD_SSL_HOSTS = (".neon.tech", ".supabase.com", ".supabase.co")
_PROCESS_FALLBACK_SECRET = secrets.token_urlsafe(48)
_cfg_logger = logging.getLogger("interview_coach.config")


def _needs_default_ssl(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.lower()
    return host.endswith(_CLOUD_SSL_HOSTS)


def normalize_async_database_url(url: str) -> str:
    """Normalize any Postgres URL (Neon, Supabase, Render, local) for SQLAlchemy + asyncpg."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme in ("postgres", "postgresql", "postgresql+psycopg", "postgresql+psycopg2"):
        scheme = "postgresql+asyncpg"

    params = dict(parse_qsl(parts.query, keep_blank_values=True))
    sslmode = params.pop("sslmode", None)
    # asyncpg rejects libpq-only parameters in the query string.
    params.pop("channel_binding", None)
    params.pop("pgbouncer", None)

    if "ssl" not in params:
        if sslmode and sslmode != "disable":
            params["ssl"] = "require"
        elif sslmode is None and _needs_default_ssl(parts.hostname):
            params["ssl"] = "require"

    query = urlencode(params)
    return urlunsplit((scheme, parts.netloc, parts.path, query, parts.fragment))


def normalize_sync_database_url(url: str) -> str:
    """Normalize any Postgres URL for psycopg (LangGraph PostgresSaver)."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme in ("postgres", "postgresql+asyncpg", "postgresql+psycopg", "postgresql+psycopg2"):
        scheme = "postgresql"

    params = dict(parse_qsl(parts.query, keep_blank_values=True))
    ssl_param = params.pop("ssl", None)
    params.pop("pgbouncer", None)

    if "sslmode" not in params:
        if ssl_param and ssl_param.lower() not in ("disable", "false", "0"):
            params["sslmode"] = "require"
        elif ssl_param is None and _needs_default_ssl(parts.hostname):
            params["sslmode"] = "require"

    query = urlencode(params)
    return urlunsplit((scheme, parts.netloc, parts.path, query, parts.fragment))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    checkpoint_url: str | None = None
    redis_url: str = ""
    neon_auth_url: str
    neon_auth_jwks_url: str = ""
    jwt_secret: str = ""
    environment: str = "development"
    debug: bool = False
    app_secret_key: str = ""
    admin_secret: str = ""
    allowed_origins: str = ""
    google_client_id: str = ""
    google_client_secret: str = ""
    google_redirect_uri: str = ""
    global_ai_daily_limit: int = 1500
    recording_retention_days: int = 30

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() in ("prod", "production")

    @property
    def effective_app_secret(self) -> str:
        val = self.app_secret_key.strip()
        if val:
            return val
        if self.is_production:
            _cfg_logger.warning("APP_SECRET_KEY is not set in production; using ephemeral per-boot secret.")
        return _PROCESS_FALLBACK_SECRET

    @property
    def parsed_allowed_origins(self) -> list[str]:
        origins = [
            o.strip().rstrip("/")
            for o in self.allowed_origins.split(",")
            if o.strip()
        ]
        if not origins and not self.is_production:
            return [
                "http://localhost:8000",
                "http://127.0.0.1:8000",
                "http://localhost:8001",
                "http://127.0.0.1:8001",
            ]
        return origins

    @property
    def async_database_url(self) -> str:
        return normalize_async_database_url(self.database_url)

    @property
    def sync_database_url(self) -> str:
        raw = self.checkpoint_url or self.database_url
        return normalize_sync_database_url(raw)

    @property
    def neon_auth_base_url(self) -> str:
        return self.neon_auth_url.strip().rstrip("/")

    @property
    def effective_neon_auth_jwks_url(self) -> str:
        if self.neon_auth_jwks_url.strip():
            return self.neon_auth_jwks_url.strip()
        return f"{self.neon_auth_base_url}/.well-known/jwks.json"

    @property
    def neon_auth_issuer(self) -> str:
        parts = urlsplit(self.neon_auth_base_url)
        return f"{parts.scheme}://{parts.netloc}"


settings = Settings()
