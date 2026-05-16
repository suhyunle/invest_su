from __future__ import annotations

import uuid
from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    Index,
    Integer,
    JSON,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class News(Base):
    __tablename__ = "news"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    url: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    url_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    analyzed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # LLM analysis results — all nullable until analyzed
    sentiment: Mapped[str | None] = mapped_column(
        Enum("positive", "negative", "neutral", "mixed", name="sentiment_enum"), nullable=True
    )
    impact_score: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    time_horizon: Mapped[str | None] = mapped_column(
        Enum(
            "intraday", "short_term", "medium_term", "long_term", name="time_horizon_enum"
        ),
        nullable=True,
    )
    sector: Mapped[str | None] = mapped_column(String(100), nullable=True)
    tickers: Mapped[list[str] | None] = mapped_column(ARRAY(Text), nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    watch_points: Mapped[list[str] | None] = mapped_column(ARRAY(Text), nullable=True)
    action: Mapped[str | None] = mapped_column(
        Enum("ignore", "watch", "alert", name="action_enum"), nullable=True
    )
    already_priced_in: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    second_order_effects: Mapped[list[str] | None] = mapped_column(ARRAY(Text), nullable=True)

    # Pre-analysis (rule-based, computed before LLM)
    pre_score: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=1)
    candidate_tickers: Mapped[list[str] | None] = mapped_column(ARRAY(Text), nullable=True)

    # Classification flags
    is_macro: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_korean: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_rumor: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Vector embedding for semantic dedup (fastembed multilingual, 384 dims)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(384), nullable=True)

    # Notification state
    slack_sent: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    slack_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Full LLM response for debugging/audit
    raw_llm_response: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    __table_args__ = (
        Index("ix_news_published_at_desc", "published_at", postgresql_ops={"published_at": "DESC"}),
        Index("ix_news_action_impact", "action", "impact_score"),
        Index("ix_news_analyzed_at", "analyzed_at"),
        Index("ix_news_slack_sent", "slack_sent", "impact_score"),
        # pgvector IVFFlat index — created manually after table creation
        # CREATE INDEX ix_news_embedding ON news USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
    )


class MacroEvent(Base):
    __tablename__ = "macro_events"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    series_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    series_name: Mapped[str] = mapped_column(String(200), nullable=False)
    event_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    actual: Mapped[float | None] = mapped_column(Numeric(12, 4), nullable=True)
    forecast: Mapped[float | None] = mapped_column(Numeric(12, 4), nullable=True)
    previous: Mapped[float | None] = mapped_column(Numeric(12, 4), nullable=True)
    # ((actual - forecast) / abs(forecast)) * 100
    surprise_pct: Mapped[float | None] = mapped_column(Numeric(10, 4), nullable=True)
    surprise_direction: Mapped[str] = mapped_column(
        Enum("beat", "miss", "inline", "unknown", name="surprise_enum"),
        nullable=False,
        default="unknown",
    )
    unit: Mapped[str | None] = mapped_column(String(50), nullable=True)
    frequency: Mapped[str | None] = mapped_column(String(50), nullable=True)
    importance: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=3)

    # LLM-generated market interpretation
    market_reaction_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    affected_assets: Mapped[list[str] | None] = mapped_column(ARRAY(Text), nullable=True)
    severity: Mapped[str | None] = mapped_column(
        Enum("low", "medium", "high", "critical", name="severity_enum"), nullable=True
    )

    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("series_id", "event_date", name="uq_macro_series_date"),
        Index("ix_macro_event_date_desc", "event_date", postgresql_ops={"event_date": "DESC"}),
    )


class KeywordFreq(Base):
    __tablename__ = "keyword_freq"

    keyword: Mapped[str] = mapped_column(String(200), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sources: Mapped[list[str] | None] = mapped_column(ARRAY(Text), nullable=True)

    __table_args__ = (
        Index("ix_keyword_freq_date", "date"),
        Index("ix_keyword_freq_count", "count", postgresql_ops={"count": "DESC"}),
    )


class PriceSnapshot(Base):
    """Daily OHLCV snapshots. Used for backtest correlation with news events."""

    __tablename__ = "price_snapshots"

    ticker: Mapped[str] = mapped_column(String(20), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    open: Mapped[float | None] = mapped_column(Numeric(16, 4), nullable=True)
    high: Mapped[float | None] = mapped_column(Numeric(16, 4), nullable=True)
    low: Mapped[float | None] = mapped_column(Numeric(16, 4), nullable=True)
    close: Mapped[float] = mapped_column(Numeric(16, 4), nullable=False)
    adj_close: Mapped[float | None] = mapped_column(Numeric(16, 4), nullable=True)
    volume: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    # Pre-computed returns for fast backtest queries
    return_1d: Mapped[float | None] = mapped_column(Numeric(10, 6), nullable=True)
    return_5d: Mapped[float | None] = mapped_column(Numeric(10, 6), nullable=True)
    return_20d: Mapped[float | None] = mapped_column(Numeric(10, 6), nullable=True)

    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (Index("ix_price_ticker_date", "ticker", "date"),)
