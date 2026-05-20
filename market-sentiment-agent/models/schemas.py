from __future__ import annotations
from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional


# ── Raw feed item coming from any source ─────────────────────────────
class FeedItem(BaseModel):
    source: str                          # "twitter" | "reuters"
    handle_or_outlet: str
    content: str
    published_at: datetime
    url: Optional[str] = None
    raw: Optional[dict] = None


# ── FinBERT + LLM enriched sentiment ─────────────────────────────────
class SentimentResult(BaseModel):
    feed_item: FeedItem
    sentiment: str                       # "positive" | "negative" | "neutral"
    score: float                         # -1.0 → +1.0
    industries: list[str]
    tickers: list[str]
    source_credibility: str              # "high" | "medium" | "low"
    is_macro_event: bool
    summary: str


# ── Per-ticker stock snapshot from Alpha Vantage ──────────────────────
class StockSnapshot(BaseModel):
    ticker: str
    price: float
    change_pct: float
    volume: int
    sector: str
    industry: str
    av_sentiment_label: Optional[str] = None   # Alpha Vantage built-in
    av_sentiment_score: Optional[float] = None


# ── Final impact assessment produced by ImpactAgent ──────────────────
class StockImpact(BaseModel):
    ticker: str
    industry: str
    current_price: float
    sentiment_score: float
    predicted_impact: str                # "bullish" | "bearish" | "neutral"
    confidence: float                    # 0.0 → 1.0
    time_horizon: str                    # "intraday" | "short-term" | "medium-term"
    key_drivers: list[str]
    risk_factors: list[str]
    industry_impact_summary: str


# ── Full pipeline state shared across all agents ──────────────────────
class AgentMessage(BaseModel):
    agent: str
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)