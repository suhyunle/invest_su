from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RSSFeedConfig:
    """Individual RSS feed definition."""

    __slots__ = ("url", "source", "is_korean", "category")

    def __init__(self, url: str, source: str, is_korean: bool = False, category: str = "general"):
        self.url = url
        self.source = source
        self.is_korean = is_korean
        self.category = category


# Default RSS feeds — ordered by signal quality
DEFAULT_RSS_FEEDS: list[RSSFeedConfig] = [
    # US — verified working
    RSSFeedConfig(
        "https://feeds.content.dowjones.io/public/rss/mw_realtimeheadlines",
        "MarketWatch",
        category="general",
    ),
    RSSFeedConfig(
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664",
        "CNBC World",
        category="general",
    ),
    RSSFeedConfig(
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10001147",
        "CNBC Earnings",
        category="earnings",
    ),
    RSSFeedConfig(
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258",
        "CNBC Economy",
        category="macro",
    ),
    RSSFeedConfig(
        "https://moxie.foxbusiness.com/google-publisher/latest.xml",
        "Fox Business",
        category="business",
    ),
    RSSFeedConfig(
        "https://feeds.a.dj.com/rss/RSSWorldNews.xml",
        "WSJ World",
        category="general",
    ),
    RSSFeedConfig(
        "https://feeds.a.dj.com/rss/WSJcomUSBusiness.xml",
        "WSJ Business",
        category="business",
    ),
    RSSFeedConfig(
        "https://www.ft.com/?format=rss",
        "Financial Times",
        category="finance",
    ),
    RSSFeedConfig(
        "https://www.investing.com/rss/news_301.rss",
        "Investing.com Economy",
        category="macro",
    ),
    RSSFeedConfig(
        "https://www.investing.com/rss/news_14.rss",
        "Investing.com Stock Market",
        category="general",
    ),
    # Korean sources
    RSSFeedConfig(
        "https://www.hankyung.com/feed/economy", "한국경제", is_korean=True, category="macro"
    ),
    RSSFeedConfig(
        "https://rss.mt.co.kr/rss/rss_finance.xml", "머니투데이", is_korean=True, category="finance"
    ),
    RSSFeedConfig(
        "https://www.edaily.co.kr/rss/finance.xml", "이데일리", is_korean=True, category="finance"
    ),
]

# FRED series to monitor: series_id → (Korean name, unit, importance 1-5)
FRED_SERIES: dict[str, tuple[str, str, int]] = {
    "FEDFUNDS": ("기준금리", "%", 5),
    "CPIAUCSL": ("CPI (소비자물가)", "YoY %", 5),
    "CPILFESL": ("Core CPI (근원물가)", "YoY %", 5),
    "PCEPI": ("PCE (개인소비지출)", "YoY %", 4),
    "PCEPILFE": ("Core PCE", "YoY %", 5),
    "UNRATE": ("실업률", "%", 4),
    "PAYEMS": ("비농업 고용", "천 명", 5),
    "DGS10": ("미국 10년 국채금리", "%", 4),
    "DGS2": ("미국 2년 국채금리", "%", 4),
    "DGS30": ("미국 30년 국채금리", "%", 3),
    "T10Y2Y": ("장단기 금리차 (10Y-2Y)", "%p", 4),
    "T10Y3M": ("장단기 금리차 (10Y-3M)", "%p", 3),
    "DTWEXBGS": ("달러 인덱스 (DXY)", "index", 4),
    "DCOILWTICO": ("WTI 유가", "USD/배럴", 4),
    "DCOILBRENTEU": ("브렌트 유가", "USD/배럴", 3),
    "VIXCLS": ("VIX (공포지수)", "index", 4),
    "SP500": ("S&P 500", "index", 3),
    "NASDAQCOM": ("NASDAQ 종합", "index", 3),
    "UMCSENT": ("미시간대 소비자심리", "index", 3),
    "ISMPMI": ("ISM 제조업 PMI", "index", 4),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM — Groq (무료 tier: 14,400 req/day)
    groq_api_key: str = Field(..., description="Groq API key — https://console.groq.com/")

    # Groq 모델 분리: 빠른 필터용 / 정밀 분석용
    fast_model: str = "llama-3.1-8b-instant"     # 필터 (~0.001s, 무료)
    smart_model: str = "llama-3.3-70b-versatile"  # 분석 (~0.5s, 무료)

    # Market Data
    fred_api_key: str = Field(..., description="FRED API key")
    news_api_key: str | None = None
    polygon_api_key: str | None = None

    # Database
    database_url: str = Field(..., description="Async PostgreSQL URL")
    database_sync_url: str = Field(..., description="Sync PostgreSQL URL for Alembic")
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_timeout: int = 30

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_url_ttl_seconds: int = 604800  # 7 days

    # Slack
    slack_bot_token: str = Field(..., description="Slack bot token (xoxb-...)")
    slack_app_token: str | None = None  # xapp-... Socket Mode용
    slack_alert_channel_id: str = Field(..., description="Channel ID for immediate alerts")
    slack_daily_channel_id: str = Field(..., description="Channel ID for daily briefs")
    slack_weekly_channel_id: str | None = None

    # Application
    environment: str = "development"
    log_level: str = "INFO"
    timezone: str = "Asia/Seoul"

    # Analysis thresholds
    min_pre_score_for_llm: int = 3
    min_impact_score_for_alert: int = 4
    semantic_dedup_threshold: float = 0.92
    trend_surge_ratio_min: float = 2.0

    # Embedding — fastembed 로컬 모델 (완전 무료, API 없음)
    # 한국어+영어 동시 지원 멀티링구얼 모델
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dimensions: int = 384  # 이 모델의 출력 차원

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        if v not in ("development", "production"):
            raise ValueError("environment must be 'development' or 'production'")
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}")
        return upper

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def rss_feeds(self) -> list[RSSFeedConfig]:
        return DEFAULT_RSS_FEEDS

    @property
    def fred_series(self) -> dict[str, tuple[str, str, int]]:
        return FRED_SERIES


settings = Settings()  # type: ignore[call-arg]
