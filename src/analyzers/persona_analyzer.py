from __future__ import annotations

import json

import structlog
from groq import AsyncGroq
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import settings

logger = structlog.get_logger(__name__)


class PersonaComment(BaseModel):
    bull: str        # 🐂 강세론자
    bear: str        # 🐻 약세론자
    macro: str       # 🏦 매크로 전략가
    scout: str       # 📡 포지션 스카우터 (수혜/피해 자산 명시)


_PERSONA_PROFILES = {
    "leclerc": {
        "full_name": "Charles Leclerc",
        "character": "강세론자. 공격적이고 낙관적. 나쁜 뉴스에서도 매수 기회를 먼저 찾는다. 빠르고 결단력 있다.",
    },
    "antonelli": {
        "full_name": "Kimi Antonelli",
        "character": "약세론자. 냉정하고 회의적. 좋은 뉴스에서도 숨겨진 리스크를 파고든다. 젊지만 날카롭다.",
    },
    "piastri": {
        "full_name": "Oscar Piastri",
        "character": "매크로 전략가. 침착하고 분석적. 금리·달러·글로벌 자금 흐름으로 연결해 생각한다. 2차 효과를 본다.",
    },
    "verstappen": {
        "full_name": "Max Verstappen",
        "character": "포지션 스카우터. 지배적이고 단호하다. 의견 없이 어디 사고 팔지만 말한다. 반드시 구체적인 티커나 자산명을 댄다.",
    },
}

_PERSONA_SYSTEM = """You are simulating four Wall Street professionals debating a financial news headline.
Each speaks in their own voice — sharp, opinionated, and specific. Write ALL responses in Korean (한국어).

The four personas:

1. BULL (강세론자): Sees opportunity. Aggressive, optimistic. Finds the bullish angle even in bad news.
   Focus: why THIS is a buying signal. Specific catalysts.

2. BEAR (약세론자): Sees hidden risk. Skeptical, contrarian. Finds the cracks even in good news.
   Focus: what could go wrong, what's being ignored, downside scenarios.

3. MACRO (매크로 전략가): Thinks in systems. Calm, analytical. Connects this event to rates, FX, global flows.
   Focus: second-order effects on bonds, dollar, EM, commodities.

4. SCOUT (포지션 스카우터): Only cares about WHERE TO POSITION. No opinions on the news itself.
   MUST name specific: tickers (NVDA, TSMC, 삼성전자 etc), sectors (반도체, 바이오 etc), assets (금, 원유, 달러, 원화 etc).
   Format: "✅ 수혜: X, Y, Z / ❌ 피해: A, B, C" — always takes a directional stance.

Rules:
- Each comment: 2 sentences MAX. Punchy, not academic.
- SCOUT must always name at least 3 specific assets/tickers.
- No hedging phrases like "~할 수도 있습니다" — speak with conviction.
- All Korean.

Output ONLY valid JSON (no markdown):
{{"bull": "한국어 2문장", "bear": "한국어 2문장", "macro": "한국어 2문장", "scout": "✅ 수혜: X, Y / ❌ 피해: A, B — 한국어 1문장 이유"}}"""


class PersonaAnalyzer:
    def __init__(self) -> None:
        self._client = AsyncGroq(api_key=settings.groq_api_key)
        self._smart = settings.smart_model
        self._fast = settings.fast_model

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=3, max=20),
        reraise=True,
    )
    async def analyze(
        self,
        title: str,
        summary: str,
        reason: str,
        sector: str,
        sentiment: str,
        impact_score: int,
        market_context: str,
    ) -> PersonaComment:
        user_msg = (
            f"뉴스 제목: {title}\n"
            f"AI 요약: {summary}\n"
            f"핵심 논리: {reason}\n"
            f"섹터: {sector} | 감성: {sentiment} | 임팩트: {impact_score}/5\n"
            f"현재 시장: {market_context}"
        )

        response = await self._client.chat.completions.create(
            model=self._smart,
            max_tokens=600,
            messages=[
                {"role": "system", "content": _PERSONA_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        )

        raw = response.choices[0].message.content.strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            cleaned = raw.strip("```json").strip("```").strip()
            data = json.loads(cleaned)

        result = PersonaComment(**data)
        logger.debug("persona analysis done", title=title[:50])
        return result

    async def chat(
        self,
        persona_key: str,
        user_message: str,
        news_context: dict,
    ) -> str:
        """Generate a single persona's reply to a user's thread message."""
        profile = _PERSONA_PROFILES[persona_key]
        title = news_context.get("title", "")
        summary = news_context.get("summary", "")
        sector = news_context.get("sector", "")

        context_block = (
            f'원본 뉴스: "{title}"\n요약: {summary}\n섹터: {sector}'
            if title else "뉴스 컨텍스트 없음"
        )

        system = (
            f"You are {profile['full_name']}, a Wall Street professional.\n"
            f"Character: {profile['character']}\n\n"
            f"{context_block}\n\n"
            "Rules:\n"
            "- Reply in Korean only\n"
            "- 2-3 sentences MAX, speak with conviction, no hedging\n"
            "- Stay in character at all times\n"
            "- If you are Max Verstappen: always name at least 2 specific tickers or assets\n"
            "- Output only the reply text, nothing else"
        )

        response = await self._client.chat.completions.create(
            model=self._fast,  # 채팅은 빠른 모델로 — 토큰 절약
            max_tokens=200,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        )
        reply = response.choices[0].message.content.strip()
        logger.debug("persona chat done", persona=persona_key)
        return reply
