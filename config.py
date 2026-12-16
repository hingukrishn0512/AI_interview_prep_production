from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from pydantic_settings import BaseSettings, SettingsConfigDict

_CLOUD_SSL_HOSTS = (".neon.tech", ".supabase.com", ".supabase.co")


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
