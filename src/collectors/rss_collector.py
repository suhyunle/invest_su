from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import feedparser
import httpx
import structlog
from bs4 import BeautifulSoup
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.collectors.base import BaseCollector, RawNews
from src.config import RSSFeedConfig, settings

logger = structlog.get_logger(__name__)

_FEED_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
_MAX_CONTENT_LENGTH = 2000  # chars — enough for LLM context, not full articles


def _strip_html(html: str | None) -> str | None:
    if not html:
        return None
    text = BeautifulSoup(html, "lxml").get_text(separator=" ", strip=True)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def _parse_published(entry: dict) -> datetime | None:
    # feedparser normalizes to time.struct_time in entry.published_parsed
    if hasattr(entry, "published_parsed") and entry.published_parsed:
        try:
            ts = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
            return ts
        except Exception:
            pass

    if hasattr(entry, "published") and entry.published:
        try:
            return parsedate_to_datetime(entry.published)
        except Exception:
            pass

    return None


class RSSCollector(BaseCollector):
    """
    Collects news from RSS feeds.

    Respects per-domain rate limiting (1 req/sec) to avoid getting blocked.
    Uses feedparser for parsing and httpx for fetching to support custom headers.
    """

    def __init__(self, feeds: list[RSSFeedConfig] | None = None) -> None:
        self._feeds = feeds or settings.rss_feeds
        self._client = httpx.AsyncClient(
            timeout=_FEED_TIMEOUT,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (compatible; invest-su/1.0; +https://github.com/invest-su)"
                )
            },
            follow_redirects=True,
        )
        # Track last fetch time per domain for rate limiting
        self._last_fetch: dict[str, float] = {}

    @property
    def name(self) -> str:
        return "rss_collector"

    async def collect(self) -> list[RawNews]:
        results: list[RawNews] = []
        tasks = [self._collect_feed(feed) for feed in self._feeds]
        collected = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(collected):
            if isinstance(result, Exception):
                logger.warning(
                    "feed collection failed",
                    feed=self._feeds[i].url,
                    error=str(result),
                )
            else:
                results.extend(result)  # type: ignore[arg-type]

        logger.info("rss collection complete", total=len(results), feeds=len(self._feeds))
        return results

    async def _collect_feed(self, feed: RSSFeedConfig) -> list[RawNews]:
        await self._rate_limit(feed.url)

        try:
            raw_content = await self._fetch_with_retry(feed.url)
        except RetryError as e:
            logger.warning("feed fetch exhausted retries", url=feed.url, error=str(e))
            return []

        parsed = feedparser.parse(raw_content)
        if parsed.bozo and not parsed.entries:
            logger.warning("malformed feed", url=feed.url, bozo_exception=str(parsed.bozo_exception))
            return []

        news_items: list[RawNews] = []
        for entry in parsed.entries[:50]:  # cap per feed
            url = getattr(entry, "link", None)
            title = getattr(entry, "title", None)
            if not url or not title:
                continue

            content_raw = (
                getattr(entry, "summary", None)
                or getattr(entry, "description", None)
                or getattr(entry, "content", [{}])[0].get("value")
            )
            content = _strip_html(content_raw)
            if content:
                content = content[:_MAX_CONTENT_LENGTH]

            news_items.append(
                RawNews(
                    url=url.strip(),
                    title=title.strip(),
                    source=feed.source,
                    content=content,
                    published_at=_parse_published(entry),
                    is_korean=feed.is_korean,
                    category=feed.category,
                )
            )

        logger.debug("feed parsed", source=feed.source, count=len(news_items))
        return news_items

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def _fetch_with_retry(self, url: str) -> bytes:
        response = await self._client.get(url)
        response.raise_for_status()
        return response.content

    async def _rate_limit(self, url: str) -> None:
        import time
        from urllib.parse import urlparse

        domain = urlparse(url).netloc
        last = self._last_fetch.get(domain, 0.0)
        elapsed = time.monotonic() - last
        if elapsed < 1.0:
            await asyncio.sleep(1.0 - elapsed)
        self._last_fetch[domain] = time.monotonic()

    async def close(self) -> None:
        await self._client.aclose()
