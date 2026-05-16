from __future__ import annotations

import asyncio
import hashlib
import json
from functools import cached_property

import redis.asyncio as aioredis
import structlog

from src.config import settings

logger = structlog.get_logger(__name__)

_CACHE_PREFIX = "embed:v2:"  # v2 = fastembed (384 dims)
_CACHE_TTL = 86400 * 7  # 7 days


class Embedder:
    """
    로컬 임베딩 — API 비용 $0, 인터넷 연결 불필요 (모델 최초 다운로드 제외).

    fastembed + paraphrase-multilingual-MiniLM-L12-v2 사용:
    - 한국어 + 영어 동시 지원
    - 384 차원
    - 최초 실행 시 ~/.cache/fastembed/ 에 모델 다운로드 (~120MB)
    - 이후 완전 오프라인 동작

    fastembed는 동기 라이브러리이므로 asyncio.to_thread로 스레드풀에서 실행.
    """

    def __init__(self, redis_client: aioredis.Redis) -> None:
        self._redis = redis_client
        self._model_name = settings.embedding_model
        self._dims = settings.embedding_dimensions
        self._lock = asyncio.Lock()
        self._initialized = False

    @cached_property
    def _model(self):
        from fastembed import TextEmbedding
        logger.info("fastembed 모델 로딩 중 (최초 1회만)", model=self._model_name)
        return TextEmbedding(self._model_name)

    async def embed(self, text: str) -> list[float]:
        """단일 텍스트 임베딩. Redis 캐시 우선."""
        cache_key = self._cache_key(text)
        cached = await self._get_cache(cache_key)
        if cached is not None:
            return cached

        embeddings = await asyncio.to_thread(self._embed_sync, [text])
        result = embeddings[0]
        await self._set_cache(cache_key, result)
        return result

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        배치 임베딩. 캐시 미스만 모델에 전달.
        순서 보장.
        """
        results: list[list[float] | None] = [None] * len(texts)
        miss_indices: list[int] = []
        miss_texts: list[str] = []

        for i, text in enumerate(texts):
            cached = await self._get_cache(self._cache_key(text))
            if cached is not None:
                results[i] = cached
            else:
                miss_indices.append(i)
                miss_texts.append(text)

        if miss_texts:
            embeddings = await asyncio.to_thread(self._embed_sync, miss_texts)
            for idx, emb in zip(miss_indices, embeddings):
                results[idx] = emb
                await self._set_cache(self._cache_key(miss_texts[miss_indices.index(idx)]), emb)

        logger.debug(
            "embed_batch",
            total=len(texts),
            cache_hits=len(texts) - len(miss_texts),
            computed=len(miss_texts),
        )
        return [r for r in results if r is not None]

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        """동기 임베딩 — 스레드풀에서 호출됨."""
        embeddings = list(self._model.embed(texts))
        return [e.tolist() for e in embeddings]

    def _cache_key(self, text: str) -> str:
        h = hashlib.sha256(f"{self._model_name}:{text}".encode()).hexdigest()
        return f"{_CACHE_PREFIX}{h}"

    async def _get_cache(self, key: str) -> list[float] | None:
        try:
            value = await self._redis.get(key)
            if value:
                return json.loads(value)
        except Exception:
            pass
        return None

    async def _set_cache(self, key: str, embedding: list[float]) -> None:
        try:
            await self._redis.setex(key, _CACHE_TTL, json.dumps(embedding))
        except Exception:
            pass
