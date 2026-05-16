from __future__ import annotations

import hashlib

import redis.asyncio as aioredis
import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from src.collectors.base import RawNews
from src.config import settings
from src.db.repository import NewsRepository
from src.processors.embedder import Embedder

logger = structlog.get_logger(__name__)

_URL_PREFIX = "url:seen:"


class Deduplicator:
    """
    Two-stage deduplication pipeline:

    Stage 1 — URL hash (Redis, O(1), ~100μs)
        Catches exact duplicates: same article from different scrapes.

    Stage 2 — Semantic similarity (pgvector, ~5ms)
        Catches near-duplicates: same event covered by multiple outlets.
        Only runs when embedding is available (post-collection).

    This order matters: Stage 1 is cheap and catches >90% of duplicates.
    Stage 2 adds cost (embedding API call) but is only triggered for novel URLs.
    """

    def __init__(self, redis_client: aioredis.Redis, embedder: Embedder) -> None:
        self._redis = redis_client
        self._embedder = embedder
        self._ttl = settings.redis_url_ttl_seconds
        self._similarity_threshold = settings.semantic_dedup_threshold

    async def filter_new(self, news_list: list[RawNews]) -> list[RawNews]:
        """Stage 1 filter — remove URL-level duplicates. Fast, no DB needed."""
        novel: list[RawNews] = []
        for item in news_list:
            url_hash = _hash_url(item.url)
            if not await self._is_url_seen(url_hash):
                novel.append(item)

        logger.info(
            "url dedup complete",
            total=len(news_list),
            novel=len(novel),
            duplicates=len(news_list) - len(novel),
        )
        return novel

    async def mark_urls_seen(self, news_list: list[RawNews]) -> None:
        """Mark all URLs as seen after successful DB insert."""
        pipe = self._redis.pipeline()
        for item in news_list:
            url_hash = _hash_url(item.url)
            key = f"{_URL_PREFIX}{url_hash}"
            pipe.setex(key, self._ttl, "1")
        await pipe.execute()

    async def is_semantic_duplicate(
        self,
        text: str,
        session: AsyncSession,
    ) -> bool:
        """
        Stage 2: Check if semantically similar news exists in the last 24h.
        Only call this after Stage 1 passes (novel URL confirmed).
        """
        try:
            embedding = await self._embedder.embed(text)
            repo = NewsRepository(session)
            similar = await repo.find_semantic_duplicates(
                embedding, threshold=self._similarity_threshold, hours=24
            )
            if similar:
                logger.debug(
                    "semantic duplicate found",
                    similar_count=len(similar),
                    threshold=self._similarity_threshold,
                )
                return True
            return False
        except Exception as e:
            # If embedding fails, err on the side of keeping the article
            logger.warning("semantic dedup failed — keeping article", error=str(e))
            return False

    async def _is_url_seen(self, url_hash: str) -> bool:
        try:
            key = f"{_URL_PREFIX}{url_hash}"
            return bool(await self._redis.exists(key))
        except Exception as e:
            # If Redis is down, fail open (keep the article — better than losing news)
            logger.warning("redis check failed — assuming novel", error=str(e))
            return False


def _hash_url(url: str) -> str:
    return hashlib.sha256(url.strip().encode()).hexdigest()
