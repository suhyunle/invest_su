from __future__ import annotations

import random
import re

import redis.asyncio as aioredis
import structlog
from slack_bolt.adapter.socket_mode.aiohttp import AsyncSocketModeHandler
from slack_bolt.async_app import AsyncApp

from src.analyzers.persona_analyzer import PersonaAnalyzer
from src.config import settings

logger = structlog.get_logger(__name__)

_BASE = "https://iuowttjkarecladizxxc.supabase.co/storage/v1/object/public/avatars"

_PERSONAS: dict[str, dict] = {
    "leclerc": {
        "name": "Charles Leclerc 🐂",
        "icon_url": f"{_BASE}/leclerc.jpeg",
    },
    "antonelli": {
        "name": "Kimi Antonelli 🐻",
        "icon_url": f"{_BASE}/antonelli.jpeg",
    },
    "piastri": {
        "name": "Oscar Piastri 🏦",
        "icon_url": f"{_BASE}/piastri.jpeg",
    },
    "verstappen": {
        "name": "Max Verstappen 📡",
        "icon_url": f"{_BASE}/verstappen.jpeg",
    },
}

_NAME_PATTERNS: dict[str, str] = {
    "leclerc":   r"(charles|leclerc|르클레르|샤를|르끌레르)",
    "antonelli": r"(kimi|antonelli|안토넬리|키미)",
    "piastri":   r"(oscar|piastri|피아스트리|오스카)",
    "verstappen": r"(max|verstappen|베르스타펜|막스)",
}


def _detect_persona(text: str) -> str:
    lower = text.lower()
    for key, pattern in _NAME_PATTERNS.items():
        if re.search(pattern, lower):
            return key
    return random.choice(list(_PERSONAS.keys()))


class SlackListener:
    def __init__(self, redis: aioredis.Redis, persona_analyzer: PersonaAnalyzer) -> None:
        self._redis = redis
        self._analyzer = persona_analyzer
        self._app = AsyncApp(token=settings.slack_bot_token)
        self._register_handlers()

    def _register_handlers(self) -> None:
        @self._app.event("message")
        async def handle_message(event: dict, client) -> None:
            thread_ts = event.get("thread_ts")
            if not thread_ts:
                return
            if event.get("bot_id") or event.get("subtype"):
                return
            if event.get("channel") != settings.slack_alert_channel_id:
                return

            text = event.get("text", "").strip()
            if not text:
                return

            ctx_raw = await self._redis.get(f"persona_thread:{thread_ts}")
            import json
            context = json.loads(ctx_raw) if ctx_raw else {}

            persona_key = _detect_persona(text)
            persona = _PERSONAS[persona_key]

            try:
                reply = await self._analyzer.chat(
                    persona_key=persona_key,
                    user_message=text,
                    news_context=context,
                )
            except Exception as e:
                logger.warning("persona chat failed", error=str(e))
                return

            try:
                await client.chat_postMessage(
                    channel=event["channel"],
                    thread_ts=thread_ts,
                    text=reply,
                    username=persona["name"],
                    icon_url=persona["icon_url"],
                    unfurl_links=False,
                )
                logger.info("persona replied", persona=persona_key)
            except Exception as e:
                logger.warning("persona reply send failed", error=str(e))

    async def start(self) -> None:
        if not settings.slack_app_token:
            logger.warning("SLACK_APP_TOKEN not set — listener disabled")
            return
        handler = AsyncSocketModeHandler(self._app, settings.slack_app_token)
        logger.info("slack listener starting (socket mode)")
        await handler.start_async()
