from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone

import redis.asyncio as aioredis
import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from src.analyzers.macro_analyzer import MacroAnalyzer
from src.analyzers.news_analyzer import NewsAnalyzer
from src.analyzers.persona_analyzer import PersonaAnalyzer
from src.analyzers.trend_analyzer import TrendAnalyzer
from src.collectors.fred_collector import FREDCollector
from src.collectors.rss_collector import RSSCollector
from src.config import settings
from src.db.models import News
from src.db.repository import MacroRepository, NewsRepository
from src.db.session import get_db
from src.notifiers.slack_listener import SlackListener
from src.notifiers.slack_notifier import SlackNotifier
from src.processors.deduplicator import Deduplicator
from src.processors.embedder import Embedder
from src.processors.pre_scorer import RuleBasedScorer

logger = structlog.get_logger(__name__)


class Scheduler:
    """
    Central orchestrator for all scheduled tasks.

    Design principle: each job is independent and idempotent.
    A job failure never blocks other jobs.
    All jobs share stateless service instances but get their own DB sessions.
    """

    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler(timezone=settings.timezone)
        self._redis: aioredis.Redis | None = None

        # Service instances — stateless, safe to share across jobs
        self._rss = RSSCollector()
        self._fred = FREDCollector()
        self._scorer = RuleBasedScorer()
        self._news_analyzer = NewsAnalyzer()
        self._macro_analyzer = MacroAnalyzer()
        self._persona_analyzer = PersonaAnalyzer()
        self._trend_analyzer = TrendAnalyzer()
        self._slack: SlackNotifier | None = None
        self._listener: SlackListener | None = None

        # Set after Redis connects
        self._embedder: Embedder | None = None
        self._deduplicator: Deduplicator | None = None

    async def start(self) -> None:
        self._redis = aioredis.from_url(settings.redis_url, decode_responses=False)
        self._embedder = Embedder(self._redis)
        self._deduplicator = Deduplicator(self._redis, self._embedder)
        self._slack = SlackNotifier(redis=self._redis)
        self._listener = SlackListener(self._redis, self._persona_analyzer)

        self._register_jobs()
        self._scheduler.start()
        logger.info("scheduler started", jobs=len(self._scheduler.get_jobs()))

    def _register_jobs(self) -> None:
        tz = settings.timezone

        # --- Data collection (lightweight, frequent) ---
        self._scheduler.add_job(
            self._job_collect_rss,
            IntervalTrigger(minutes=15),
            id="collect_rss_market_hours",
            name="RSS 수집 (장중)",
            max_instances=1,
            coalesce=True,
        )

        # --- LLM analysis batch (heavier, less frequent) ---
        self._scheduler.add_job(
            self._job_analyze_news,
            IntervalTrigger(minutes=60),
            id="analyze_news_batch",
            name="뉴스 LLM 분석 배치",
            max_instances=1,
            coalesce=True,
        )

        # --- Slack alerts for pending high-impact news ---
        self._scheduler.add_job(
            self._job_send_pending_alerts,
            IntervalTrigger(minutes=10),
            id="send_pending_alerts",
            name="미전송 알림 발송",
            max_instances=1,
            coalesce=True,
        )

        # --- FRED macro data (daily) ---
        self._scheduler.add_job(
            self._job_collect_fred,
            CronTrigger(hour=7, minute=0, timezone=tz),
            id="collect_fred_daily",
            name="FRED 거시지표 수집",
            max_instances=1,
        )

        # --- Morning brief ---
        self._scheduler.add_job(
            self._job_morning_brief,
            CronTrigger(hour=8, minute=0, timezone=tz),
            id="morning_brief",
            name="모닝 브리프",
            max_instances=1,
        )

        # --- Evening market wrap ---
        self._scheduler.add_job(
            self._job_evening_summary,
            CronTrigger(hour=16, minute=0, timezone=tz),
            id="evening_summary",
            name="마켓 리캡",
            max_instances=1,
        )

        # --- Trend aggregation (nightly) ---
        self._scheduler.add_job(
            self._job_aggregate_trends,
            CronTrigger(hour=23, minute=0, timezone=tz),
            id="aggregate_trends",
            name="트렌드 집계",
            max_instances=1,
        )

        # --- Weekly trend report (Friday) ---
        self._scheduler.add_job(
            self._job_weekly_trend_report,
            CronTrigger(day_of_week="fri", hour=17, minute=0, timezone=tz),
            id="weekly_trend_report",
            name="주간 트렌드 리포트",
            max_instances=1,
        )

    # -------------------------------------------------------------------------
    # Job implementations
    # -------------------------------------------------------------------------

    async def _job_collect_rss(self) -> None:
        logger.info("job started", job="collect_rss")
        try:
            from datetime import timedelta
            raw_news = await self._rss.collect()
            if not raw_news:
                return

            # 24시간 이내 뉴스만 처리 — 오래된 기사가 RSS에 남아있는 경우 제거
            cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
            raw_news = [n for n in raw_news if n.published_at is None or n.published_at > cutoff]
            if not raw_news:
                logger.debug("no recent news after time filter")
                return

            # Stage 1: URL dedup (Redis)
            novel = await self._deduplicator.filter_new(raw_news)
            if not novel:
                logger.debug("no novel news after url dedup")
                return

            # Pre-score and build News models
            news_models: list[News] = []
            for item in novel:
                pre_score = self._scorer.compute_pre_score(item.title, item.content)
                candidate_tickers = self._scorer.extract_candidate_tickers(item.title, item.content)
                is_macro = self._scorer.is_macro_news(item.title, item.content)

                from src.db.repository import NewsRepository
                url_hash = NewsRepository.compute_url_hash(item.url)

                news_models.append(
                    News(
                        id=item.id,
                        url=item.url,
                        url_hash=url_hash,
                        title=item.title,
                        content=item.content,
                        source=item.source,
                        published_at=item.published_at,
                        pre_score=pre_score,
                        candidate_tickers=candidate_tickers or None,
                        is_macro=is_macro,
                        is_korean=item.is_korean,
                    )
                )

            # Persist (insert-or-ignore on URL conflict)
            async with get_db() as session:
                repo = NewsRepository(session)
                inserted = await repo.bulk_save(news_models)

            # Mark URLs as seen in Redis only after successful DB insert
            if inserted > 0:
                await self._deduplicator.mark_urls_seen(novel)

            logger.info("rss collection done", raw=len(raw_news), novel=len(novel), inserted=inserted)

        except Exception as e:
            logger.error("job failed", job="collect_rss", error=str(e), exc_info=True)

    async def _job_analyze_news(self) -> None:
        logger.info("job started", job="analyze_news")
        try:
            async with get_db() as session:
                repo = NewsRepository(session)
                unanalyzed = await repo.get_unanalyzed(limit=50)

            if not unanalyzed:
                logger.debug("no unanalyzed news")
                return

            # Build market context string (injected into all LLM calls this batch)
            market_context = await self._build_market_context()

            items = [
                {
                    "id": str(n.id),
                    "title": n.title,
                    "content": n.content,
                    "source": n.source,
                    "pre_score": n.pre_score,
                    "candidate_tickers": n.candidate_tickers or [],
                }
                for n in unanalyzed
            ]

            results = await self._news_analyzer.analyze_batch(items, market_context)

            # Persist results
            async with get_db() as session:
                repo = NewsRepository(session)
                for news_id, result in results:
                    if isinstance(result, Exception):
                        logger.warning("analysis error skipped", news_id=news_id, error=str(result))
                        continue
                    await repo.mark_analyzed(news_id, result.model_dump())

            logger.info("analysis batch done", analyzed=len(results))

        except Exception as e:
            logger.error("job failed", job="analyze_news", error=str(e), exc_info=True)

    async def _job_send_pending_alerts(self) -> None:
        try:
            async with get_db() as session:
                repo = NewsRepository(session)
                pending = await repo.get_pending_slack(
                    min_impact=settings.min_impact_score_for_alert
                )

            for news in pending:
                if news.raw_llm_response:
                    from src.analyzers.news_analyzer import NewsAnalysisResult
                    try:
                        analysis = NewsAnalysisResult(**news.raw_llm_response)

                        # Generate persona commentary — best-effort, non-blocking
                        persona = None
                        try:
                            market_context = await self._build_market_context()
                            persona = await self._persona_analyzer.analyze(
                                title=news.title,
                                summary=analysis.summary or "",
                                reason=analysis.reason or "",
                                sector=analysis.sector or "미분류",
                                sentiment=analysis.sentiment or "neutral",
                                impact_score=analysis.impact_score,
                                market_context=market_context,
                            )
                        except Exception as pe:
                            logger.warning("persona analysis failed", news_id=str(news.id), error=str(pe))

                        sent = await self._slack.send_alert(news, analysis, persona)  # type: ignore[union-attr]
                        if sent:
                            async with get_db() as session:
                                repo = NewsRepository(session)
                                await repo.mark_slack_sent(str(news.id))
                    except Exception as e:
                        logger.warning("alert send failed", news_id=str(news.id), error=str(e))

        except Exception as e:
            logger.error("job failed", job="send_pending_alerts", error=str(e), exc_info=True)

    async def _job_collect_fred(self) -> None:
        logger.info("job started", job="collect_fred")
        try:
            events = await self._fred.collect_all()
            async with get_db() as session:
                repo = MacroRepository(session)
                for event in events:
                    await repo.save_event(event)
            logger.info("fred collection done", count=len(events))
        except Exception as e:
            logger.error("job failed", job="collect_fred", error=str(e), exc_info=True)

    async def _job_morning_brief(self) -> None:
        logger.info("job started", job="morning_brief")
        try:
            macro_snapshot = await self._fred.get_dashboard()

            async with get_db() as session:
                repo = NewsRepository(session)
                overnight_news = await repo.get_recent(hours=12, min_impact=3, limit=10)

            top_summaries = [n.summary for n in overnight_news if n.summary]
            macro_summary = await self._macro_analyzer.generate_daily_summary(
                macro_snapshot, top_summaries
            )

            await self._slack.send_morning_brief(
                macro_summary=macro_summary,
                top_news=overnight_news,
                macro_snapshot=macro_snapshot,
                upcoming_events=[],  # TODO: wire up FRED release calendar
            )
        except Exception as e:
            logger.error("job failed", job="morning_brief", error=str(e), exc_info=True)

    async def _job_evening_summary(self) -> None:
        logger.info("job started", job="evening_summary")
        try:
            async with get_db() as session:
                repo = NewsRepository(session)
                today_alerts = await repo.get_recent(hours=24, min_impact=3, limit=20)

            if today_alerts:
                summaries = [n.summary for n in today_alerts if n.summary]
                macro_snapshot = await self._fred.get_dashboard()
                market_explanation = await self._macro_analyzer.generate_daily_summary(
                    macro_snapshot, summaries
                )
            else:
                market_explanation = "오늘은 특별한 시장 이슈가 없었습니다."

            await self._slack.send_evening_summary(
                today_alerts=today_alerts,
                market_move_explanation=market_explanation,
            )
        except Exception as e:
            logger.error("job failed", job="evening_summary", error=str(e), exc_info=True)

    async def _job_aggregate_trends(self) -> None:
        logger.info("job started", job="aggregate_trends")
        try:
            async with get_db() as session:
                repo = NewsRepository(session)
                recent_news = await repo.get_recent(hours=24, min_impact=1, limit=200)

            items = [
                {"title": n.title, "content": n.content, "source": n.source}
                for n in recent_news
            ]

            async with get_db() as session:
                await self._trend_analyzer.update_keyword_freq(items, session)

            logger.info("trend aggregation done", articles=len(items))
        except Exception as e:
            logger.error("job failed", job="aggregate_trends", error=str(e), exc_info=True)

    async def _job_weekly_trend_report(self) -> None:
        logger.info("job started", job="weekly_trend_report")
        try:
            async with get_db() as session:
                themes = await self._trend_analyzer.get_trending_themes(session, top_n=10)

            trend_summary = await self._trend_analyzer.generate_trend_summary(themes)
            week_label = datetime.now(timezone.utc).strftime("W%V %Y")

            await self._slack.send_weekly_trend_report(themes, trend_summary, week_label)
        except Exception as e:
            logger.error("job failed", job="weekly_trend_report", error=str(e), exc_info=True)

    async def _build_market_context(self) -> str:
        """Fetches current macro snapshot and formats it as a context string for LLM."""
        try:
            snapshot = await self._fred.get_dashboard()
            lines = []
            for sid, data in snapshot.items():
                if data.get("value") is not None:
                    change = data.get("change")
                    change_str = f" ({change:+.3f})" if change is not None else ""
                    lines.append(f"{data['name']}: {data['value']}{data.get('unit','')}{change_str}")
            return "\n".join(lines) if lines else "시장 데이터 없음"
        except Exception as e:
            logger.warning("market context build failed", error=str(e))
            return "시장 데이터 일시적으로 사용 불가"

    async def stop(self) -> None:
        self._scheduler.shutdown(wait=False)
        await self._rss.close()
        await self._fred.close()
        if self._redis:
            await self._redis.aclose()
        logger.info("scheduler stopped")
