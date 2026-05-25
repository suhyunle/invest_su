from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config import settings
from src.db.models import Base

logger = structlog.get_logger(__name__)

engine = create_async_engine(
    settings.database_url,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_timeout=60,
    pool_pre_ping=True,
    echo=False,
    connect_args={"timeout": 60},
)

AsyncSessionFactory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,  # prevent lazy load errors after commit
    autoflush=False,
)


@asynccontextmanager
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionFactory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Create all tables and extensions. Idempotent. Retries on transient failures."""
    import asyncio
    import sqlalchemy

    for attempt in range(1, 6):
        try:
            async with engine.begin() as conn:
                await conn.execute(sqlalchemy.text("CREATE EXTENSION IF NOT EXISTS vector"))
                await conn.run_sync(Base.metadata.create_all)
            logger.info("database initialized", tables=list(Base.metadata.tables.keys()))
            return
        except Exception as e:
            logger.warning("db init failed, retrying", attempt=attempt, error=str(e))
            if attempt == 5:
                raise
            await asyncio.sleep(5 * attempt)


async def health_check() -> bool:
    try:
        async with engine.connect() as conn:
            await conn.execute(__import__("sqlalchemy").text("SELECT 1"))
        return True
    except Exception as e:
        logger.error("database health check failed", error=str(e))
        return False
