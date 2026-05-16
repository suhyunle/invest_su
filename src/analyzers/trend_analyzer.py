from __future__ import annotations

import re
from collections import Counter
from datetime import date

import structlog
from groq import AsyncGroq
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.db.repository import KeywordRepository

logger = structlog.get_logger(__name__)


class TrendingTheme(BaseModel):
    keyword: str
    surge_ratio: float
    count_24h: int
    avg_daily_7d: float
    signal_strength: str  # "약함" / "보통" / "강함" / "매우 강함"
    related_tickers: list[str] = []


# Stop words — filtered from keyword extraction
_STOP_WORDS_EN = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "that",
    "this", "these", "those", "it", "its", "they", "their", "there",
    "here", "when", "where", "who", "which", "how", "what", "why",
    "said", "says", "report", "reports", "according", "amid", "after",
    "over", "up", "down", "into", "about", "more", "new", "year",
}
_STOP_WORDS_KR = {
    "의", "이", "가", "을", "를", "은", "는", "에", "에서", "으로", "로",
    "과", "와", "이다", "있다", "하다", "되다", "않다", "없다", "같다",
    "위해", "통해", "대해", "관해", "관련", "발표", "예정", "전망", "분석",
    "전문가", "업계", "시장", "한편", "이번", "지난", "올해", "내년",
    "오늘", "내일", "현재", "최근", "이후", "이전",
}

# Financial signal keywords to explicitly track (boosted extraction)
_SIGNAL_KEYWORDS = {
    "FOMC", "CPI", "PCE", "NFP", "VIX", "PMI", "GDP", "ISM",
    "AI", "반도체", "금리", "인플레이션", "경기침체", "관세",
    "실적", "가이던스", "배터리", "EV", "바이오", "FDA",
    "삼성전자", "엔비디아", "TSMC", "애플", "테슬라",
}

_MIN_KEYWORD_LENGTH = 3
_MAX_KEYWORD_LENGTH = 30


def _signal_strength(surge_ratio: float) -> str:
    if surge_ratio >= 10:
        return "매우 강함"
    elif surge_ratio >= 5:
        return "강함"
    elif surge_ratio >= 3:
        return "보통"
    return "약함"


class TrendAnalyzer:
    def __init__(self) -> None:
        self._client = AsyncGroq(api_key=settings.groq_api_key)

    def extract_keywords(self, text: str) -> list[str]:
        """
        Extracts meaningful keywords from news title+content.

        Strategy:
        1. Always include known signal keywords if present
        2. Extract capitalized proper nouns (English)
        3. Filter stop words and short tokens
        """
        found: list[str] = []

        # Always include signal keywords if they appear
        for kw in _SIGNAL_KEYWORDS:
            if re.search(re.escape(kw), text, re.IGNORECASE):
                found.append(kw)

        # English proper nouns (capitalized, 3+ chars, not stop words)
        en_tokens = re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", text)
        for token in en_tokens:
            if token.lower() not in _STOP_WORDS_EN and _MIN_KEYWORD_LENGTH <= len(token) <= _MAX_KEYWORD_LENGTH:
                found.append(token)

        # Korean compound words (2+ chars between spaces/punctuation)
        kr_tokens = re.findall(r"[가-힣]{2,10}", text)
        for token in kr_tokens:
            if token not in _STOP_WORDS_KR:
                found.append(token)

        # Deduplicate while preserving order
        seen: set[str] = set()
        result: list[str] = []
        for kw in found:
            if kw not in seen:
                seen.add(kw)
                result.append(kw)

        return result[:30]  # cap per article

    async def update_keyword_freq(
        self, news_items: list[dict], session: AsyncSession
    ) -> None:
        """
        Batch update keyword frequency table.
        news_items: list of dicts with keys: title, content (optional), source
        """
        today = date.today()
        repo = KeywordRepository(session)
        total_updates = 0

        for item in news_items:
            text = item.get("title", "") + " " + (item.get("content") or "")
            keywords = self.extract_keywords(text)
            source = item.get("source", "unknown")

            for kw in keywords:
                await repo.increment(kw, today, source)
                total_updates += 1

        logger.info("keyword freq updated", articles=len(news_items), keyword_updates=total_updates)

    async def get_trending_themes(self, session: AsyncSession, top_n: int = 10) -> list[TrendingTheme]:
        repo = KeywordRepository(session)
        raw = await repo.get_trending(
            top_n=top_n, surge_ratio_min=settings.trend_surge_ratio_min
        )

        themes = []
        for row in raw:
            themes.append(
                TrendingTheme(
                    keyword=row["keyword"],
                    surge_ratio=float(row["surge_ratio"]),
                    count_24h=int(row["count_today"]),
                    avg_daily_7d=float(row["avg_daily_7d"]),
                    signal_strength=_signal_strength(float(row["surge_ratio"])),
                )
            )
        return themes

    async def generate_trend_summary(self, themes: list[TrendingTheme]) -> str:
        """Generate a Korean weekly trend summary for Slack."""
        if not themes:
            return "이번 주 특별히 급증한 키워드가 없습니다."

        theme_lines = "\n".join(
            f"- {t.keyword}: 7일 평균 대비 {t.surge_ratio:.1f}배 급증 "
            f"(오늘 {t.count_24h}회, 신호 강도: {t.signal_strength})"
            for t in themes[:10]
        )

        system = """You are a sell-side strategist writing a weekly thematic summary in Korean.
Given trending keywords from financial news, identify:
1. The dominant market narrative this week
2. Which sectors/themes are gaining momentum
3. What this suggests about market sentiment

Write 4-5 bullet points in Korean. Be specific about investment implications.
Use "•" for bullets."""

        response = await self._client.chat.completions.create(
            model=settings.smart_model,
            max_tokens=600,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"이번 주 급증 키워드:\n{theme_lines}"},
            ],
        )
        return response.choices[0].message.content.strip()
