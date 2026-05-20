import json
import re
from datetime import datetime, timezone
from transformers import pipeline as hf_pipeline
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from config.settings import LLM_MODEL, INDUSTRY_STOCK_MAP, HIGH_CONVICTION_THRESHOLD
from graph.state import PipelineState
from models.schemas import FeedItem, AgentMessage

# ── FinBERT — fine-tuned financial sentiment model ────────────────────
_finbert = hf_pipeline(
    "text-classification",
    model="ProsusAI/finbert",
    tokenizer="ProsusAI/finbert",
    top_k=None
)

llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

INDUSTRY_KEYWORDS: dict[str, list[str]] = {
    "tech":       ["apple", "microsoft", "nvidia", "google", "meta", "ai", "chip", "semiconductor"],
    "energy":     ["oil", "gas", "exxon", "chevron", "opec", "crude", "energy", "pipeline"],
    "finance":    ["bank", "fed", "interest rate", "jpmorgan", "goldman", "inflation", "rate hike"],
    "healthcare": ["fda", "drug", "pharma", "vaccine", "biotech", "johnson", "pfizer"],
    "ev":         ["tesla", "electric vehicle", "ev", "rivian", "lucid", "battery"],
    "crypto":     ["bitcoin", "crypto", "coinbase", "blockchain", "ethereum"],
}

CREDIBILITY_MAP: dict[str, str] = {
    "reuters":      "high",
    "federalreserve": "high",
    "goldmansachs": "high",
    "jimcramer":    "medium",
    "chamath":      "medium",
    "elonmusk":     "medium",
    "wsjmarkets":   "high",
}

ENRICHMENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a financial NLP analyst. Given a list of FinBERT sentiment results, "
        "return a JSON array enriching each with:\n"
        "  - is_macro_event (bool): true if this affects broader economy not just one stock\n"
        "  - confidence_adjustment (float -0.2 to +0.2): adjust score for context quality\n"
        "Only return valid JSON array, no markdown fences."
    )),
    ("human", "Sentiment results:\n{sentiments}\n\nReturn enriched JSON array.")
])


def _finbert_score(text: str) -> tuple[str, float]:
    labels = _finbert(text[:512])[0]
    score_map = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}
    weighted = sum(score_map[l["label"]] * l["score"] for l in labels)
    top_label = max(labels, key=lambda x: x["score"])["label"]
    return top_label, round(weighted, 4)


def _extract_industries_tickers(text: str) -> tuple[list[str], list[str]]:
    lower = text.lower()
    industries, tickers = [], []
    for ind, keywords in INDUSTRY_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            industries.append(ind)
            tickers.extend(INDUSTRY_STOCK_MAP.get(ind, []))
    # Explicit $TICKER mentions
    mentioned = re.findall(r'\$([A-Z]{1,5})\b', text)
    tickers.extend(mentioned)
    return list(set(industries)), list(set(tickers))


def sentiment_agent_node(state: PipelineState) -> dict:
    raw_sentiments: list[dict] = []

    for item_dict in state["feed_items"]:
        try:
            item = FeedItem(
                source=item_dict["source"],
                handle_or_outlet=item_dict["handle_or_outlet"],
                content=item_dict["content"],
                published_at=item_dict.get("published_at", datetime.now(timezone.utc)),
                url=item_dict.get("url"),
            )
        except Exception:
            continue

        sentiment_label, score = _finbert_score(item.content)
        industries, tickers     = _extract_industries_tickers(item.content)
        credibility              = CREDIBILITY_MAP.get(item.handle_or_outlet.lower(), "low")

        raw_sentiments.append({
            "source":             item.source,
            "handle_or_outlet":   item.handle_or_outlet,
            "content":            item.content[:200],
            "sentiment":          sentiment_label,
            "score":              score,
            "industries":         industries,
            "tickers":            tickers,
            "source_credibility": credibility,
            "is_macro_event":     False,   # enriched by LLM below
            "summary":            f"{item.source.upper()} | {item.handle_or_outlet}: {sentiment_label} ({score:+.3f})",
        })

    # LLM enrichment pass — macro tagging and confidence adjustment
    if raw_sentiments:
        try:
            chain    = ENRICHMENT_PROMPT | llm
            response = chain.invoke({"sentiments": json.dumps(raw_sentiments[:25], default=str)})
            enriched = json.loads(response.content)
            for i, extra in enumerate(enriched):
                if i < len(raw_sentiments):
                    raw_sentiments[i]["is_macro_event"]  = extra.get("is_macro_event", False)
                    adj = extra.get("confidence_adjustment", 0.0)
                    raw_sentiments[i]["score"] = round(
                        max(-1.0, min(1.0, raw_sentiments[i]["score"] + adj)), 4
                    )
        except Exception as exc:
            print(f"[SentimentAgent] LLM enrichment error: {exc}")

    # High-conviction tickers flagged for deep research
    tickers_to_research = list({
        ticker
        for s in raw_sentiments
        for ticker in s["tickers"]
        if abs(s["score"]) >= HIGH_CONVICTION_THRESHOLD
    })

    msg = AgentMessage(
        agent="SentimentAgent",
        content=(
            f"Analyzed {len(raw_sentiments)} items. "
            f"{len(tickers_to_research)} tickers flagged for deep research: "
            f"{tickers_to_research}"
        )
    )
    return {
        "sentiments":          raw_sentiments,
        "tickers_to_research": tickers_to_research,
        "messages":            [msg],
    }