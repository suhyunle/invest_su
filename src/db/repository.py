from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta, timezone

import structlog
from sqlalchemy import Select, and_, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import KeywordFreq, MacroEvent, News, PriceSnapshot

logger = structlog.get_logger(__name__)


class NewsRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(self, news: News) -> News:
        self._session.add(news)
        await self._session.flush()
        return news

    async def bulk_save(self, news_list: list[News]) -> int:
        """Insert-or-ignore on URL conflict. Returns count of newly inserted rows."""
        if not news_list:
            return 0

        rows = [
            {
                "id": n.id,
                "url": n.url,
                "url_hash": n.url_hash,
                "title": n.title,
                "content": n.content,
                "source": n.source,
                "published_at": n.published_at,
                "collected_at": n.collected_at or datetime.now(timezone.utc),
                "pre_score": n.pre_score,
                "candidate_tickers": n.candidate_tickers,
                "is_macro": n.is_macro,
                "is_korean": n.is_korean,
            }
            for n in news_list
        ]

        stmt = (
            insert(News)
            .values(rows)
            .on_conflict_do_nothing(index_elements=["url"])
            .returning(News.id)
        )
        result = await self._session.execute(stmt)
        inserted = len(result.fetchall())
        logger.debug("bulk_save news", total=len(rows), inserted=inserted)
        return inserted

    async def get_unanalyzed(self, limit: int = 100) -> list[News]:
        """Fetch news that passed pre_score threshold but haven't been LLM-analyzed yet."""
        stmt: Select = (
            select(News)
            .where(
                and_(
                    News.analyzed_at.is_(None),
                    News.pre_score >= 3,
                )
            )
            .order_by(News.pre_score.desc(), News.collected_at.asc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_recent(
        self, hours: int = 24, min_impact: int = 1, limit: int = 50
    ) -> list[News]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        stmt = (
            select(News)
            .where(
                and_(
                    News.published_at >= cutoff,
                    News.impact_score >= min_impact,
                    News.analyzed_at.isnot(None),
                )
            )
            .order_by(News.impact_score.desc(), News.published_at.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_unembedded(self, limit: int = 200) -> list[News]:
        """Fetch analyzed news without embeddings — for semantic dedup backfill."""
        stmt = (
            select(News)
            .where(
                and_(
                    News.embedding.is_(None),
                    News.analyzed_at.isnot(None),
                )
            )
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_pending_slack(self, min_impact: int = 4) -> list[News]:
        stmt = (
            select(News)
            .where(
                and_(
                    News.slack_sent.is_(False),
                    News.impact_score >= min_impact,
                    News.action == "alert",
                    News.analyzed_at.isnot(None),
                )
            )
            .order_by(News.impact_score.desc(), News.published_at.desc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_ticker(
        self, ticker: str, days: int = 30, limit: int = 50
    ) -> list[News]:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        stmt = (
            select(News)
            .where(
                and_(
                    News.published_at >= cutoff,
                    News.tickers.any(ticker.upper()),  # type: ignore[arg-type]
                )
            )
            .order_by(News.published_at.desc())
            .limit(limit)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def find_semantic_duplicates(
        self, embedding: list[float], threshold: float = 0.92, hours: int = 24
    ) -> list[News]:
        """pgvector cosine similarity search. Returns news closer than threshold."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        # 1 - cosine_distance = cosine_similarity
        stmt = text("""
            SELECT id FROM news
            WHERE collected_at > :cutoff
            AND embedding IS NOT NULL
            AND 1 - (embedding <=> CAST(:embedding AS vector)) > :threshold
            LIMIT 5
        """)
        result = await self._session.execute(
            stmt,
            {
                "cutoff": cutoff,
                "embedding": str(embedding),
                "threshold": threshold,
            },
        )
        ids = [row[0] for row in result.fetchall()]
        if not ids:
            return []
        news_result = await self._session.execute(select(News).where(News.id.in_(ids)))
        return list(news_result.scalars().all())

    async def mark_analyzed(
        self,
        news_id: str,
        analysis: dict,
        analyzed_at: datetime | None = None,
    ) -> None:
        await self._session.execute(
            update(News)
            .where(News.id == news_id)
            .values(
                analyzed_at=analyzed_at or datetime.now(timezone.utc),
                sentiment=analysis.get("sentiment"),
                impact_score=analysis.get("impact_score"),
                time_horizon=analysis.get("time_horizon"),
                sector=analysis.get("sector"),
                tickers=analysis.get("related_tickers"),
                summary=analysis.get("summary"),
                reason=analysis.get("reason"),
                watch_points=analysis.get("watch_points"),
                action=analysis.get("action"),
                already_priced_in=analysis.get("already_priced_in"),
                confidence=analysis.get("confidence"),
                second_order_effects=analysis.get("second_order_effects"),
                raw_llm_response=analysis,
            )
        )

    async def mark_slack_sent(self, news_id: str) -> None:
        await self._session.execute(
            update(News)
            .where(News.id == news_id)
            .values(slack_sent=True, slack_sent_at=datetime.now(timezone.utc))
        )

    async def update_embedding(self, news_id: str, embedding: list[float]) -> None:
        await self._session.execute(
            update(News).where(News.id == news_id).values(embedding=str(embedding))
        )

    async def url_exists(self, url_hash: str) -> bool:
        result = await self._session.execute(
            select(News.id).where(News.url_hash == url_hash).limit(1)
        )
        return result.scalar_one_or_none() is not None

    @staticmethod
    def compute_url_hash(url: str) -> str:
        return hashlib.sha256(url.encode()).hexdigest()


class MacroRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save_event(self, event: MacroEvent) -> MacroEvent:
        stmt = (
            insert(MacroEvent)
            .values(
                id=event.id,
                series_id=event.series_id,
                series_name=event.series_name,
                event_date=event.event_date,
                actual=event.actual,
                forecast=event.forecast,
                previous=event.previous,
                surprise_pct=event.surprise_pct,
                surprise_direction=event.surprise_direction,
                unit=event.unit,
                frequency=event.frequency,
                importance=event.importance,
            )
            .on_conflict_do_update(
                constraint="uq_macro_series_date",
                set_={
                    "actual": event.actual,
                    "surprise_pct": event.surprise_pct,
                    "surprise_direction": event.surprise_direction,
                },
            )
        )
        await self._session.execute(stmt)
        return event

    async def get_latest(self, series_id: str) -> MacroEvent | None:
        result = await self._session.execute(
            select(MacroEvent)
            .where(MacroEvent.series_id == series_id)
            .order_by(MacroEvent.event_date.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_history(self, series_id: str, limit: int = 24) -> list[MacroEvent]:
        result = await self._session.execute(
            select(MacroEvent)
            .where(MacroEvent.series_id == series_id)
            .order_by(MacroEvent.event_date.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_latest_snapshot(self) -> dict[str, MacroEvent]:
        """Return the most recent value for each tracked series."""
        subq = (
            select(MacroEvent.series_id, func.max(MacroEvent.event_date).label("max_date"))
            .group_by(MacroEvent.series_id)
            .subquery()
        )
        result = await self._session.execute(
            select(MacroEvent).join(
                subq,
                and_(
                    MacroEvent.series_id == subq.c.series_id,
                    MacroEvent.event_date == subq.c.max_date,
                ),
            )
        )
        return {e.series_id: e for e in result.scalars().all()}

    async def update_interpretation(
        self, series_id: str, event_date: date, note: str, affected_assets: list[str], severity: str
    ) -> None:
        await self._session.execute(
            update(MacroEvent)
            .where(
                and_(
                    MacroEvent.series_id == series_id,
                    MacroEvent.event_date == event_date,
                )
            )
            .values(
                market_reaction_note=note,
                affected_assets=affected_assets,
                severity=severity,
            )
        )


class KeywordRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def increment(self, keyword: str, dt: date, source: str) -> None:
        stmt = (
            insert(KeywordFreq)
            .values(keyword=keyword, date=dt, count=1, sources=[source])
            .on_conflict_do_update(
                constraint="keyword_freq_pkey",
                set_={
                    "count": KeywordFreq.count + 1,
                    "sources": func.array_append(KeywordFreq.sources, source),
                },
            )
        )
        await self._session.execute(stmt)

    async def get_trending(
        self,
        top_n: int = 15,
        surge_ratio_min: float = 2.0,
    ) -> list[dict]:
        """
        Returns keywords where today's count is surge_ratio_min x the 7-day daily average.
        """
        today = date.today()
        week_ago = today - timedelta(days=7)

        stmt = text("""
            WITH today AS (
                SELECT keyword, count as count_today
                FROM keyword_freq
                WHERE date = :today
            ),
            weekly_avg AS (
                SELECT keyword, AVG(count) as avg_count
                FROM keyword_freq
                WHERE date BETWEEN :week_ago AND :yesterday
                GROUP BY keyword
            )
            SELECT
                t.keyword,
                t.count_today,
                COALESCE(w.avg_count, 0) as avg_daily_7d,
                CASE
                    WHEN COALESCE(w.avg_count, 0) = 0 THEN t.count_today::float
                    ELSE t.count_today::float / w.avg_count
                END as surge_ratio
            FROM today t
            LEFT JOIN weekly_avg w ON t.keyword = w.keyword
            HAVING CASE
                    WHEN COALESCE(w.avg_count, 0) = 0 THEN t.count_today::float
                    ELSE t.count_today::float / w.avg_count
                END >= :surge_ratio_min
            ORDER BY surge_ratio DESC
            LIMIT :top_n
        """)

        result = await self._session.execute(
            stmt,
            {
                "today": today,
                "week_ago": week_ago,
                "yesterday": today - timedelta(days=1),
                "surge_ratio_min": surge_ratio_min,
                "top_n": top_n,
            },
        )
        return [dict(row._mapping) for row in result.fetchall()]


class PriceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def bulk_upsert(self, snapshots: list[PriceSnapshot]) -> int:
        if not snapshots:
            return 0
        rows = [
            {
                "ticker": s.ticker,
                "date": s.date,
                "open": s.open,
                "high": s.high,
                "low": s.low,
                "close": s.close,
                "adj_close": s.adj_close,
                "volume": s.volume,
                "return_1d": s.return_1d,
                "return_5d": s.return_5d,
                "return_20d": s.return_20d,
            }
            for s in snapshots
        ]
        stmt = (
            insert(PriceSnapshot)
            .values(rows)
            .on_conflict_do_update(
                constraint="price_snapshots_pkey",
                set_={
                    "close": insert(PriceSnapshot).excluded.close,
                    "adj_close": insert(PriceSnapshot).excluded.adj_close,
                    "return_1d": insert(PriceSnapshot).excluded.return_1d,
                    "return_5d": insert(PriceSnapshot).excluded.return_5d,
                    "return_20d": insert(PriceSnapshot).excluded.return_20d,
                },
            )
        )
        await self._session.execute(stmt)
        return len(rows)

    async def get_returns_after_news(
        self, ticker: str, news_date: date, max_horizon_days: int = 20
    ) -> dict[str, float | None]:
        """For backtesting: fetch returns 1d/5d/20d after a news event."""
        result = await self._session.execute(
            select(PriceSnapshot)
            .where(
                and_(
                    PriceSnapshot.ticker == ticker,
                    PriceSnapshot.date > news_date,
                    PriceSnapshot.date <= news_date + timedelta(days=max_horizon_days + 5),
                )
            )
            .order_by(PriceSnapshot.date.asc())
            .limit(30)
        )
        rows = list(result.scalars().all())
        if not rows:
            return {"return_1d": None, "return_5d": None, "return_20d": None}

        base_close = None
        closes: dict[int, float] = {}
        for i, row in enumerate(rows):
            if i == 0:
                base_close = float(row.close)
            if base_close:
                closes[i + 1] = (float(row.close) - base_close) / base_close

        return {
            "return_1d": closes.get(1),
            "return_5d": closes.get(5),
            "return_20d": closes.get(20),
        }
