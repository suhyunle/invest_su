from __future__ import annotations

import uuid
from datetime import date, datetime, timezone

import httpx
import structlog
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import settings
from src.db.models import MacroEvent

logger = structlog.get_logger(__name__)

_FRED_BASE = "https://api.stlouisfed.org/fred"
_TIMEOUT = httpx.Timeout(20.0, connect=5.0)

# Observation frequency labels from FRED
_FREQ_LABELS: dict[str, str] = {
    "d": "일별",
    "w": "주별",
    "bw": "격주",
    "m": "월별",
    "q": "분기별",
    "sa": "반기별",
    "a": "연별",
}


def _surprise_direction(actual: float | None, forecast: float | None) -> str:
    if actual is None or forecast is None:
        return "unknown"
    diff_pct = abs((actual - forecast) / max(abs(forecast), 0.0001)) * 100
    if diff_pct < 0.5:  # within 0.5% → inline
        return "inline"
    return "beat" if actual > forecast else "miss"


def _surprise_pct(actual: float | None, forecast: float | None) -> float | None:
    if actual is None or forecast is None:
        return None
    denominator = max(abs(forecast), 0.0001)
    return round(((actual - forecast) / denominator) * 100, 4)


class FREDCollector:
    """
    Fetches macroeconomic time series from the St. Louis Fed FRED API.

    Each series is fetched as: latest observation + previous observation.
    Surprise calculation requires a forecast value, which FRED doesn't provide.
    Forecasts can be injected externally (e.g., from Bloomberg consensus) or
    left as None — the direction will be "unknown" until a forecast is set.
    """

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=_FRED_BASE,
            timeout=_TIMEOUT,
            params={"api_key": settings.fred_api_key, "file_type": "json"},
        )

    @property
    def name(self) -> str:
        return "fred_collector"

    async def collect_all(self) -> list[MacroEvent]:
        """Fetch all configured FRED series. Returns MacroEvent objects ready to persist."""
        events: list[MacroEvent] = []
        for series_id, (series_name, unit, importance) in settings.fred_series.items():
            try:
                event = await self._fetch_series(series_id, series_name, unit, importance)
                if event:
                    events.append(event)
            except Exception as e:
                logger.warning("fred series fetch failed", series_id=series_id, error=str(e))

        logger.info("fred collection complete", count=len(events))
        return events

    async def _fetch_series(
        self, series_id: str, series_name: str, unit: str, importance: int
    ) -> MacroEvent | None:
        obs = await self._fetch_observations(series_id, limit=2)
        if not obs:
            return None

        latest = obs[0]
        previous = obs[1] if len(obs) > 1 else None

        try:
            actual = float(latest["value"])
        except (ValueError, KeyError):
            logger.debug("no numeric value for series", series_id=series_id, value=latest.get("value"))
            return None

        try:
            prev_value = float(previous["value"]) if previous else None
        except (ValueError, TypeError):
            prev_value = None

        event_date_str = latest.get("date", "")
        try:
            event_date = date.fromisoformat(event_date_str)
        except ValueError:
            event_date = date.today()

        freq = await self._fetch_frequency(series_id)

        return MacroEvent(
            id=uuid.uuid4(),
            series_id=series_id,
            series_name=series_name,
            event_date=event_date,
            actual=actual,
            forecast=None,  # Populated externally from consensus data
            previous=prev_value,
            surprise_pct=None,
            surprise_direction="unknown",
            unit=unit,
            frequency=freq,
            importance=importance,
        )

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.TimeoutException)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=16),
        reraise=True,
    )
    async def _fetch_observations(self, series_id: str, limit: int = 2) -> list[dict]:
        resp = await self._client.get(
            "/series/observations",
            params={
                "series_id": series_id,
                "sort_order": "desc",
                "limit": limit,
                "observation_start": "2000-01-01",
            },
        )
        resp.raise_for_status()
        data = resp.json()
        obs = data.get("observations", [])
        # FRED returns "." for missing values — filter those out
        return [o for o in obs if o.get("value") and o["value"] != "."]

    async def _fetch_frequency(self, series_id: str) -> str | None:
        try:
            resp = await self._client.get("/series", params={"series_id": series_id})
            resp.raise_for_status()
            data = resp.json()
            series = data.get("seriess", [{}])[0]
            freq_short = series.get("frequency_short", "").lower()
            return _FREQ_LABELS.get(freq_short, freq_short) or None
        except Exception:
            return None

    async def get_dashboard(self) -> dict[str, dict]:
        """
        Returns a structured snapshot of current macro conditions.
        Designed to be injected into LLM system prompts as market context.
        """
        events = await self.collect_all()
        snapshot: dict[str, dict] = {}

        for event in events:
            snapshot[event.series_id] = {
                "name": event.series_name,
                "value": float(event.actual) if event.actual is not None else None,
                "unit": event.unit,
                "date": event.event_date.isoformat() if event.event_date else None,
                "previous": float(event.previous) if event.previous is not None else None,
                "change": (
                    round(float(event.actual) - float(event.previous), 4)
                    if event.actual is not None and event.previous is not None
                    else None
                ),
            }

        return snapshot

    async def close(self) -> None:
        await self._client.aclose()
