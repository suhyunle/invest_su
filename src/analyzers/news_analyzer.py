from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal

import structlog
from groq import AsyncGroq
from pydantic import BaseModel, Field, field_validator
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import settings

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Output schema — mirrors the agreed JSON spec, with investment-specific fields
# ---------------------------------------------------------------------------
class NewsAnalysisResult(BaseModel):
    related_tickers: list[str] = Field(default_factory=list)
    sector: str = ""
    sentiment: Literal["positive", "negative", "neutral", "mixed"] = "neutral"
    impact_score: int = Field(ge=1, le=5)
    time_horizon: Literal["intraday", "short_term", "medium_term", "long_term"] = "short_term"
    summary: str = ""
    reason: str = ""
    watch_points: list[str] = Field(default_factory=list)
    action: Literal["ignore", "watch", "alert"] = "watch"
    already_priced_in: bool = False
    confidence: float = Field(ge=0.0, le=1.0, default=0.7)
    second_order_effects: list[str] = Field(default_factory=list)

    @field_validator("impact_score")
    @classmethod
    def clamp_impact(cls, v: int) -> int:
        return max(1, min(5, v))

    @field_validator("related_tickers")
    @classmethod
    def uppercase_tickers(cls, v: list[str]) -> list[str]:
        return [t.upper() for t in v]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
_FILTER_SYSTEM = """You are a financial news relevance filter at a hedge fund.
Classify the headline as relevant or not for equity market analysis.

Output ONLY valid JSON on a single line: {"relevant": true, "reason": "one sentence"}

relevant=true: macro data (CPI/FOMC/GDP/NFP/PMI/rates), earnings/guidance, M&A, bankruptcy, CEO change, regulatory shock, commodity price moves.
relevant=false: sports, lifestyle, generic tech with no market impact, analyst ratings alone.

Do not add explanation outside the JSON."""

_ANALYSIS_SYSTEM = """You are a senior portfolio manager at a top quantitative hedge fund, 20+ years experience.
Analyze financial news for actionable market impact. Write ALL text fields in Korean (한국어).

Market context: {market_context}
Date: {today}

Analysis steps:
1. What happened (facts)
2. Was it a surprise vs consensus?
3. Which assets move immediately and in which direction?
4. Second-order effects (e.g., rate hike → dollar up → EM selloff → commodity prices fall)
5. Already priced in? (was this widely anticipated?)
6. Time horizon of the effect
7. What data/events to watch next to confirm the thesis

CRITICAL: All string fields (summary, reason, watch_points, second_order_effects) MUST be written in Korean (한국어). Do NOT leave them empty.

impact_score rules:
- 5: FOMC surprise, major earnings shock, unexpected macro data
- 4: Significant macro event, large-cap earnings, M&A announcement
- 3: Sector news, policy signal, mid-cap event
- 1-2: Noise, fully anticipated

Output ONLY a JSON object (no markdown, no text before or after):
{{"related_tickers": ["TICKER1"], "sector": "섹터명", "sentiment": "positive", "impact_score": 4, "time_horizon": "short_term", "summary": "한국어로 2-3문장. 왜 중요한지 설명.", "reason": "한국어로 핵심 투자 논리 설명.", "watch_points": ["한국어 모니터링 포인트 1", "포인트 2"], "action": "alert", "already_priced_in": false, "confidence": 0.85, "second_order_effects": ["한국어 2차 효과 설명"]}}"""


class NewsAnalyzer:
    def __init__(self) -> None:
        self._client = AsyncGroq(api_key=settings.groq_api_key)
        self._fast = settings.fast_model
        self._smart = settings.smart_model

    async def filter_with_haiku(self, title: str, source: str) -> tuple[bool, str]:
        """
        Fast relevance filter using llama-3.1-8b-instant (무료, 빠름).
        Returns (is_relevant, reason).
        """
        try:
            response = await self._client.chat.completions.create(
                model=self._fast,
                max_tokens=100,
                messages=[
                    {"role": "system", "content": _FILTER_SYSTEM},
                    {"role": "user", "content": f"Source: {source}\nHeadline: {title}"},
                ],
            )
            text = response.choices[0].message.content.strip()
            data = json.loads(text)
            return bool(data.get("relevant", False)), data.get("reason", "")
        except Exception as e:
            logger.warning("fast filter failed — defaulting to relevant", error=str(e))
            return True, "filter error"

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        reraise=True,
    )
    async def analyze(
        self,
        title: str,
        content: str | None,
        source: str,
        pre_score: int,
        candidate_tickers: list[str],
        market_context: str,
    ) -> NewsAnalysisResult:
        """Full LLM analysis using llama-3.3-70b-versatile (무료, 고품질)."""
        content_block = f"\n\nContent:\n{content[:1500]}" if content else ""
        user_message = (
            f"Source: {source}\n"
            f"Rule-based pre-score: {pre_score}/5\n"
            f"Candidate tickers from regex: {candidate_tickers or 'none detected'}\n"
            f"Headline: {title}"
            f"{content_block}"
        )

        system_prompt = _ANALYSIS_SYSTEM.format(
            market_context=market_context,
            today=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )

        response = await self._client.chat.completions.create(
            model=self._smart,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )

        raw_text = response.choices[0].message.content.strip()

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            # Sometimes models wrap JSON in markdown — strip it
            cleaned = raw_text.strip("```json").strip("```").strip()
            data = json.loads(cleaned)

        result = NewsAnalysisResult(**data)
        logger.debug(
            "news analyzed",
            title=title[:60],
            impact=result.impact_score,
            action=result.action,
            priced_in=result.already_priced_in,
        )
        return result

    async def analyze_batch(
        self,
        items: list[dict[str, Any]],
        market_context: str,
    ) -> list[tuple[str, NewsAnalysisResult | Exception]]:
        """
        Analyze multiple news items concurrently.
        Returns list of (news_id, result_or_exception).
        """
        import asyncio

        # Limit concurrency — Sonnet has per-minute token limits
        semaphore = asyncio.Semaphore(5)

        async def analyze_one(item: dict) -> tuple[str, NewsAnalysisResult | Exception]:
            async with semaphore:
                news_id = item["id"]
                # Step 1: Haiku filter
                relevant, _ = await self.filter_with_haiku(item["title"], item["source"])
                if not relevant and item["pre_score"] < 4:
                    return news_id, NewsAnalysisResult(
                        impact_score=1,
                        action="ignore",
                        summary="자동 필터 — 시장 영향도 낮음",
                        reason="빠른 필터에서 관련성 없음으로 분류",
                        confidence=0.9,
                    )

                # Step 2: Sonnet analysis
                try:
                    result = await self.analyze(
                        title=item["title"],
                        content=item.get("content"),
                        source=item["source"],
                        pre_score=item.get("pre_score", 3),
                        candidate_tickers=item.get("candidate_tickers") or [],
                        market_context=market_context,
                    )
                    return news_id, result
                except Exception as e:
                    logger.error("analysis failed", news_id=news_id, error=str(e))
                    return news_id, e

        tasks = [analyze_one(item) for item in items]
        return list(await asyncio.gather(*tasks))
