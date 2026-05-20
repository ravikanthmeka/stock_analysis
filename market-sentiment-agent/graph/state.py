from __future__ import annotations
from typing import TypedDict, Annotated
import operator
from models.schemas import AgentMessage


class PipelineState(TypedDict):
    # Raw feed data collected by FeedAgent
    feed_items:            list[dict]

    # FinBERT + LLM enriched sentiment per feed item
    sentiments:            list[dict]

    # Tickers flagged for deep-dive research (high conviction signals)
    tickers_to_research:   list[str]

    # Alpha Vantage snapshots keyed by ticker
    stock_data:            dict[str, dict]

    # Final impact objects produced by ImpactAgent
    impacts:               list[dict]

    # Markdown report string produced by ReportAgent
    report:                str

    # Append-only message log across all agents
    messages:              Annotated[list[AgentMessage], operator.add]