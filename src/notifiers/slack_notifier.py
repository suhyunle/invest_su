from __future__ import annotations

import json
from datetime import datetime, timezone

import redis.asyncio as aioredis
import structlog
from slack_sdk.errors import SlackApiError
from slack_sdk.web.async_client import AsyncWebClient

from src.analyzers.macro_analyzer import MacroImpactNote
from src.analyzers.news_analyzer import NewsAnalysisResult
from src.analyzers.persona_analyzer import PersonaComment
from src.analyzers.trend_analyzer import TrendingTheme
from src.config import settings
from src.db.models import News

logger = structlog.get_logger(__name__)

# Slack Block Kit emoji mapping
_SENTIMENT_EMOJI = {
    "positive": "🟢",
    "negative": "🔴",
    "neutral": "⚪",
    "mixed": "🟡",
}
_IMPACT_BAR = {1: "▪️", 2: "▪️▪️", 3: "▪️▪️▪️", 4: "▪️▪️▪️▪️", 5: "🔥🔥🔥🔥🔥"}
_HORIZON_KR = {
    "intraday": "당일",
    "short_term": "단기(수일)",
    "medium_term": "중기(수주)",
    "long_term": "장기(수개월+)",
}


def _divider() -> dict:
    return {"type": "divider"}


def _section(text: str) -> dict:
    return {"type": "section", "text": {"type": "mrkdwn", "text": text}}


def _header(text: str) -> dict:
    return {"type": "header", "text": {"type": "plain_text", "text": text, "emoji": True}}


def _context(text: str) -> dict:
    return {"type": "context", "elements": [{"type": "mrkdwn", "text": text}]}


class SlackNotifier:
    """
    Sends structured financial alerts to Slack using Block Kit.

    Three channel strategy:
    - alert_channel: immediate alerts (impact >= 4)
    - daily_channel: morning/evening briefs
    - weekly_channel: trend reports (optional)
    """

    def __init__(self, redis: aioredis.Redis | None = None) -> None:
        self._client = AsyncWebClient(token=settings.slack_bot_token)
        self._redis = redis
        self._alert_ch = settings.slack_alert_channel_id
        self._daily_ch = settings.slack_daily_channel_id
        self._weekly_ch = settings.slack_weekly_channel_id or settings.slack_daily_channel_id

    async def send_alert(
        self,
        news: News,
        analysis: NewsAnalysisResult,
        persona: PersonaComment | None = None,
    ) -> bool:
        """Immediate alert for high-impact news (impact_score >= 4)."""
        sentiment_emoji = _SENTIMENT_EMOJI.get(analysis.sentiment, "⚪")
        impact_bar = _IMPACT_BAR.get(analysis.impact_score, "▪️")
        priced_in_badge = "🏷️ 선반영 가능성 있음" if analysis.already_priced_in else "⚡ 신규 정보"
        confidence_pct = f"{int(analysis.confidence * 100)}%"

        blocks = [
            _header(f"{sentiment_emoji} [{analysis.impact_score}/5] {news.title[:80]}"),
            _section(analysis.summary or "요약 없음"),
            _divider(),
            _section(
                f"*섹터:* {analysis.sector or '미분류'}   "
                f"*시계:* {_HORIZON_KR.get(analysis.time_horizon, analysis.time_horizon)}\n"
                f"*관련 종목:* {' '.join(f'`{t}`' for t in analysis.related_tickers) or '없음'}"
            ),
            _section(
                f"*투자 논리:*\n{analysis.reason}\n\n"
                f"*2차 효과:*\n"
                + ("\n".join(f"• {e}" for e in analysis.second_order_effects) or "해당 없음")
            ),
        ]

        if analysis.watch_points:
            blocks.append(
                _section("*모니터링 포인트:*\n" + "\n".join(f"• {w}" for w in analysis.watch_points))
            )

        blocks.append(
            _context(
                f"{priced_in_badge}   신뢰도: {confidence_pct}   "
                f"임팩트: {impact_bar}   출처: {news.source}   "
                f"발행: {news.published_at.strftime('%m/%d %H:%M') if news.published_at else 'N/A'}"
            )
        )

        if news.url:
            blocks.append(_section(f"<{news.url}|🔗 원문 보기>"))

        thread_ts = await self._post_get_ts(
            self._alert_ch, blocks, text=f"[{analysis.impact_score}/5] {news.title}"
        )
        if thread_ts:
            for emoji in ("rocket", "bear", "eyes", "moneybag"):
                await self._add_reaction(self._alert_ch, thread_ts, emoji)
            if persona:
                await self._post_persona_thread(self._alert_ch, thread_ts, persona)
            # Store context in Redis so the listener can reference it when user replies
            if self._redis:
                ctx = json.dumps({
                    "title": news.title,
                    "summary": analysis.summary or "",
                    "sector": analysis.sector or "",
                    "sentiment": analysis.sentiment or "",
                })
                await self._redis.setex(f"persona_thread:{thread_ts}", 48 * 3600, ctx)

        return thread_ts is not None

    async def send_morning_brief(
        self,
        macro_summary: str,
        top_news: list[News],
        macro_snapshot: dict,
        upcoming_events: list[str],
    ) -> bool:
        """Daily morning brief — sent at ~8am KST."""
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        vix = macro_snapshot.get("VIXCLS", {}).get("value")
        sp500 = macro_snapshot.get("SP500", {}).get("value")
        dxy = macro_snapshot.get("DTWEXBGS", {}).get("value")
        rate_10y = macro_snapshot.get("DGS10", {}).get("value")
        wti = macro_snapshot.get("DCOILWTICO", {}).get("value")

        quick_stats = (
            f"S&P500 `{sp500:,.0f}`" if sp500 else ""
            + (f"   VIX `{vix:.1f}`" if vix else "")
            + (f"   10Y `{rate_10y:.2f}%`" if rate_10y else "")
            + (f"   DXY `{dxy:.1f}`" if dxy else "")
            + (f"   WTI `${wti:.1f}`" if wti else "")
        )

        blocks = [
            _header(f"📊 모닝 브리프 — {now_str}"),
        ]

        if quick_stats.strip():
            blocks.append(_section(f"*시장 스냅샷*\n{quick_stats}"))

        blocks.append(_divider())
        blocks.append(_section(f"*거시경제 요약*\n{macro_summary}"))

        if top_news:
            blocks.append(_divider())
            news_lines = []
            for n in top_news[:5]:
                impact = n.impact_score or 0
                emoji = _SENTIMENT_EMOJI.get(n.sentiment or "neutral", "⚪")
                news_lines.append(
                    f"{emoji} *[{impact}/5]* {n.title[:70]}\n"
                    f"  ↳ {n.summary[:100] if n.summary else '분석 중'}"
                )
            blocks.append(_section("*어젯밤 주요 뉴스*\n" + "\n\n".join(news_lines)))

        if upcoming_events:
            blocks.append(_divider())
            blocks.append(
                _section("*이번 주 예정 이벤트*\n" + "\n".join(f"• {e}" for e in upcoming_events[:5]))
            )

        blocks.append(_context("invest-su 자동 분석 | FRED + Claude AI"))
        return await self._post(self._daily_ch, blocks, text=f"모닝 브리프 — {now_str}")

    async def send_evening_summary(
        self,
        today_alerts: list[News],
        market_move_explanation: str,
    ) -> bool:
        """Market wrap — sent at ~4pm KST (market close or after US open)."""
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        blocks = [
            _header(f"🌆 마켓 리캡 — {now_str}"),
            _section(f"*오늘 시장 해석*\n{market_move_explanation}"),
        ]

        if today_alerts:
            blocks.append(_divider())
            lines = []
            for n in today_alerts[:8]:
                impact = n.impact_score or 0
                emoji = _SENTIMENT_EMOJI.get(n.sentiment or "neutral", "⚪")
                lines.append(f"{emoji} [{impact}/5] {n.title[:70]}")
            blocks.append(_section("*오늘 주요 이슈*\n" + "\n".join(lines)))

        blocks.append(_context("invest-su 자동 분석"))
        return await self._post(self._daily_ch, blocks, text=f"마켓 리캡 — {now_str}")

    async def send_weekly_trend_report(
        self,
        trending_themes: list[TrendingTheme],
        trend_summary: str,
        week_label: str,
    ) -> bool:
        """Friday weekly trend report."""
        blocks = [
            _header(f"📈 주간 트렌드 리포트 — {week_label}"),
            _section(trend_summary),
            _divider(),
        ]

        if trending_themes:
            theme_lines = []
            for t in trending_themes[:10]:
                bar = "█" * min(int(t.surge_ratio), 10)
                theme_lines.append(
                    f"`{t.keyword}` {bar} {t.surge_ratio:.1f}x "
                    f"({t.count_24h}회 / 평균 {t.avg_daily_7d:.0f}회) — {t.signal_strength}"
                )
            blocks.append(_section("*급증 키워드 Top 10*\n" + "\n".join(theme_lines)))

        blocks.append(_context("invest-su 자동 분석 | 7일 빈도 대비 급증률 기준"))
        return await self._post(self._weekly_ch, blocks, text=f"주간 트렌드 리포트 — {week_label}")

    async def send_macro_alert(self, note: MacroImpactNote) -> bool:
        """Immediate alert for significant macro data releases."""
        severity_emoji = {"low": "⚪", "medium": "🟡", "high": "🔴", "critical": "🚨"}.get(
            note.severity, "⚪"
        )

        blocks = [
            _header(f"{severity_emoji} 거시경제 발표 — {note.series_name}"),
            _section(
                f"*실제:* `{note.actual}` vs *예상:* `{note.forecast if note.forecast else 'N/A'}`"
                + (f" | *이전:* `{note.previous}`" if note.previous else "")
            ),
            _section(note.actual_vs_forecast_summary),
            _divider(),
            _section(f"*시장 영향:*\n{note.market_direction}"),
            _section(f"*설명:*\n{note.explanation}"),
            _section(
                "*영향 자산:* " + " | ".join(f"`{a}`" for a in note.affected_assets)
            ),
            _context(f"심각도: {note.severity.upper()} | invest-su 자동 분석"),
        ]

        return await self._post(
            self._alert_ch, blocks, text=f"거시경제 발표: {note.series_name}"
        )

    async def _post_get_ts(self, channel: str, blocks: list[dict], text: str = "") -> str | None:
        """Posts a message and returns the thread_ts on success, None on failure."""
        try:
            resp = await self._client.chat_postMessage(
                channel=channel,
                blocks=blocks,
                text=text,
                unfurl_links=False,
                unfurl_media=False,
            )
            logger.info("slack message sent", channel=channel, text=text[:60])
            return resp["ts"]
        except SlackApiError as e:
            logger.error(
                "slack send failed",
                channel=channel,
                error=str(e),
                error_code=e.response.get("error"),
            )
            return None

    async def _post_persona_thread(
        self, channel: str, thread_ts: str, persona: PersonaComment
    ) -> None:
        """Posts each persona as a separate thread reply, then seeds a reaction on each."""
        _BASE = "https://iuowttjkarecladizxxc.supabase.co/storage/v1/object/public/avatars"
        voices = [
            ("Charles Leclerc 🐂", f"{_BASE}/leclerc.jpeg",   f"📈 {persona.bull}",  "chart_with_upwards_trend"),
            ("Kimi Antonelli 🐻",  f"{_BASE}/antonelli.jpeg", f"📉 {persona.bear}",  "chart_with_downwards_trend"),
            ("Oscar Piastri 🏦",   f"{_BASE}/piastri.jpeg",   f"🏦 {persona.macro}", "thinking_face"),
            ("Max Verstappen 📡",  f"{_BASE}/verstappen.jpeg",f"📡 {persona.scout}", "dart"),
        ]
        for username, icon_url, text, reaction in voices:
            try:
                resp = await self._client.chat_postMessage(
                    channel=channel,
                    thread_ts=thread_ts,
                    text=text,
                    username=username,
                    icon_url=icon_url,
                    unfurl_links=False,
                )
                await self._add_reaction(channel, resp["ts"], reaction)
            except SlackApiError as e:
                logger.warning("persona thread post failed", username=username, error=str(e))

    async def _add_reaction(self, channel: str, ts: str, emoji: str) -> None:
        try:
            await self._client.reactions_add(channel=channel, timestamp=ts, name=emoji)
        except SlackApiError as e:
            logger.warning("reaction add failed", emoji=emoji, error=str(e))

    async def _post(self, channel: str, blocks: list[dict], text: str = "") -> bool:
        try:
            await self._client.chat_postMessage(
                channel=channel,
                blocks=blocks,
                text=text,  # fallback for notifications
                unfurl_links=False,
                unfurl_media=False,
            )
            logger.info("slack message sent", channel=channel, text=text[:60])
            return True
        except SlackApiError as e:
            logger.error(
                "slack send failed",
                channel=channel,
                error=str(e),
                error_code=e.response.get("error"),
            )
            return False

    async def health_check(self) -> bool:
        try:
            response = await self._client.auth_test()
            return bool(response.get("ok"))
        except Exception as e:
            logger.error("slack health check failed", error=str(e))
            return False
