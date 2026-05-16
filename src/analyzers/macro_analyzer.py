from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Literal

import structlog
from groq import AsyncGroq
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import settings

logger = structlog.get_logger(__name__)


class MacroImpactNote(BaseModel):
    series_id: str
    series_name: str
    actual: float | None
    forecast: float | None
    previous: float | None
    actual_vs_forecast_summary: str  # e.g., "예상 3.2% 대비 실제 3.0%"
    market_direction: str  # e.g., "금리 인하 기대 강화 → 주식 상승, 달러 약세"
    affected_assets: list[str]
    severity: Literal["low", "medium", "high", "critical"]
    explanation: str  # Korean, 2-3 sentences for non-experts


_MACRO_SYSTEM = """You are a fixed-income and macro strategist at a top-tier hedge fund.

Analyze economic data releases and explain:
1. What the number means (in plain Korean)
2. Whether it beat or missed consensus (surprise direction and magnitude)
3. Immediate and secondary market effects (bonds, equities, FX, commodities)
4. How this changes the Fed/central bank reaction function

Be specific about direction: "10년 국채금리 하락, 달러 약세, S&P 선물 상승" beats vague statements.
Write all explanations in Korean.

Respond ONLY with valid JSON:
{
  "actual_vs_forecast_summary": "예상 X% 대비 실제 Y% — 한 줄 요약",
  "market_direction": "자산별 방향성. 예: 국채금리 하락, 주식 상승, 달러 약세",
  "affected_assets": ["미국 주식", "미국 국채", "달러", "금"],
  "severity": "low|medium|high|critical",
  "explanation": "Korean 2-3 sentences. Why does this number matter? What are investors watching?"
}
"""


_YIELD_CURVE_INTERPRETATION = {
    "normal": ("정상 (장기 > 단기)", "경기 확장 기대, 일반적인 환경"),
    "flat": ("플래트닝 (장단기 유사)", "경기 불확실성 증가, 금리 정점 신호 가능"),
    "inverted": ("역전 (단기 > 장기)", "역사적으로 경기침체 선행 지표. 평균 6~18개월 후 침체"),
}


class MacroAnalyzer:
    def __init__(self) -> None:
        self._client = AsyncGroq(api_key=settings.groq_api_key)
        self._smart = settings.smart_model
        self._fast = settings.fast_model

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=2, min=4, max=20),
        reraise=True,
    )
    async def analyze_release(
        self,
        series_id: str,
        series_name: str,
        actual: float | None,
        forecast: float | None,
        previous: float | None,
        unit: str = "",
    ) -> MacroImpactNote:
        """Analyze a single macro data release."""
        user_msg = (
            f"지표: {series_name} ({series_id})\n"
            f"단위: {unit}\n"
            f"실제: {actual}\n"
            f"예상 (consensus): {forecast if forecast is not None else '없음'}\n"
            f"이전: {previous}\n"
            f"분석일: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
        )

        response = await self._client.chat.completions.create(
            model=self._smart,
            max_tokens=600,
            messages=[
                {"role": "system", "content": _MACRO_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        )

        raw = response.choices[0].message.content.strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            cleaned = raw.strip("```json").strip("```").strip()
            data = json.loads(cleaned)

        return MacroImpactNote(
            series_id=series_id,
            series_name=series_name,
            actual=actual,
            forecast=forecast,
            previous=previous,
            **data,
        )

    def interpret_yield_curve(
        self, rate_2y: float | None, rate_10y: float | None
    ) -> dict[str, str]:
        """
        Returns yield curve status with investment implication.
        Uses T10Y2Y spread — negative spread = inversion.
        """
        if rate_2y is None or rate_10y is None:
            return {"status": "데이터 없음", "spread": "N/A", "implication": ""}

        spread = rate_10y - rate_2y
        spread_str = f"{spread:+.2f}%p"

        if spread > 0.5:
            key = "normal"
        elif spread > -0.1:
            key = "flat"
        else:
            key = "inverted"

        label, implication = _YIELD_CURVE_INTERPRETATION[key]
        return {
            "status": label,
            "spread": spread_str,
            "implication": implication,
            "rate_2y": f"{rate_2y:.2f}%",
            "rate_10y": f"{rate_10y:.2f}%",
        }

    async def generate_daily_summary(
        self, macro_snapshot: dict[str, dict], top_news_summaries: list[str]
    ) -> str:
        """
        Generates a Korean daily macro summary for Slack morning brief.
        Combines FRED data snapshot with top news context.
        """
        macro_lines = []
        for sid, data in macro_snapshot.items():
            if data.get("value") is not None:
                change_str = ""
                if data.get("change") is not None:
                    change_str = f" (전일 대비 {data['change']:+.3f})"
                macro_lines.append(
                    f"- {data['name']}: {data['value']}{data.get('unit', '')}{change_str}"
                )

        yield_curve = self.interpret_yield_curve(
            rate_2y=macro_snapshot.get("DGS2", {}).get("value"),
            rate_10y=macro_snapshot.get("DGS10", {}).get("value"),
        )

        system = """You are a macro strategist writing a morning brief in Korean.
Write a concise (5-7 bullet points) macro summary for an equity investor.
Focus on: what changed, what it means for stocks/bonds/FX, what to watch today.
Do NOT use markdown headers. Use "•" for bullets. Korean only."""

        user_msg = (
            f"=== 거시경제 스냅샷 ===\n"
            + "\n".join(macro_lines)
            + f"\n\n수익률 곡선: {yield_curve['status']} (스프레드 {yield_curve['spread']})\n"
            + f"시사점: {yield_curve['implication']}\n\n"
            + "=== 오늘 주요 뉴스 ===\n"
            + "\n".join(f"- {s}" for s in top_news_summaries[:5])
        )

        response = await self._client.chat.completions.create(
            model=self._fast,
            max_tokens=800,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
        )
        return response.choices[0].message.content.strip()
