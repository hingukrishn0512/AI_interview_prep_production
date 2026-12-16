from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from config import settings

# statement_cache_size=0 ensures compatibility with transaction poolers
# (Neon -pooler, Supabase PgBouncer :6543) as well as direct Postgres connections.
# pool_recycle=300 prevents stale sockets across serverless scale-to-zero wakes.
engine = create_async_engine(
    settings.async_database_url,
    pool_pre_ping=True,
    pool_recycle=300,
    pool_size=5,
    max_overflow=5,
    connect_args={"statement_cache_size": 0},
)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_db():
    async with SessionLocal() as db:
        yield db
