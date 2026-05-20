import requests
from langchain_core.tools import tool
from config.settings import ALPHA_VANTAGE_API_KEY, ALPHA_VANTAGE_BASE_URL


def _av_get(params: dict) -> dict:
    params["apikey"] = ALPHA_VANTAGE_API_KEY
    resp = requests.get(ALPHA_VANTAGE_BASE_URL, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


@tool
def get_stock_quote(ticker: str) -> dict:
    """
    Fetch a real-time stock quote for a given ticker symbol.

    Args:
        ticker: Stock ticker symbol e.g. 'AAPL', 'NVDA'.
    """
    try:
        data = _av_get({"function": "GLOBAL_QUOTE", "symbol": ticker})
        q = data.get("Global Quote", {})
        return {
            "ticker": ticker,
            "price": float(q.get("05. price", 0)),
            "change_pct": float(q.get("10. change percent", "0%").replace("%", "")),
            "volume": int(q.get("06. volume", 0)),
            "previous_close": float(q.get("08. previous close", 0)),
        }
    except Exception as exc:
        return {"error": str(exc), "ticker": ticker}


@tool
def get_company_overview(ticker: str) -> dict:
    """
    Fetch company fundamentals including sector, industry, P/E ratio and description.

    Args:
        ticker: Stock ticker symbol.
    """
    try:
        data = _av_get({"function": "OVERVIEW", "symbol": ticker})
        return {
            "ticker": ticker,
            "name": data.get("Name"),
            "sector": data.get("Sector"),
            "industry": data.get("Industry"),
            "market_cap": data.get("MarketCapitalization"),
            "pe_ratio": data.get("PERatio"),
            "52_week_high": data.get("52WeekHigh"),
            "52_week_low": data.get("52WeekLow"),
            "description": data.get("Description", "")[:300],
        }
    except Exception as exc:
        return {"error": str(exc), "ticker": ticker}


@tool
def get_news_sentiment(ticker: str) -> dict:
    """
    Fetch Alpha Vantage built-in news sentiment score for a ticker.
    Returns overall sentiment label and score averaged from recent articles.

    Args:
        ticker: Stock ticker symbol.
    """
    try:
        data = _av_get({"function": "NEWS_SENTIMENT", "tickers": ticker})
        feed = data.get("feed", [])[:10]
        if not feed:
            return {"ticker": ticker, "sentiment_label": "neutral", "sentiment_score": 0.0}

        scores = []
        for article in feed:
            for ts in article.get("ticker_sentiment", []):
                if ts.get("ticker") == ticker:
                    scores.append(float(ts.get("ticker_sentiment_score", 0)))

        avg_score = sum(scores) / len(scores) if scores else 0.0
        label = "positive" if avg_score > 0.1 else "negative" if avg_score < -0.1 else "neutral"

        return {
            "ticker": ticker,
            "sentiment_label": label,
            "sentiment_score": round(avg_score, 4),
            "articles_analyzed": len(scores),
        }
    except Exception as exc:
        return {"error": str(exc), "ticker": ticker}


@tool
def get_top_gainers_losers() -> dict:
    """
    Fetch today's top gaining and losing stocks from Alpha Vantage.
    Useful for detecting broad market momentum.
    """
    try:
        data = _av_get({"function": "TOP_GAINERS_LOSERS"})
        return {
            "top_gainers": data.get("top_gainers", [])[:5],
            "top_losers":  data.get("top_losers",  [])[:5],
            "most_active": data.get("most_actively_traded", [])[:5],
        }
    except Exception as exc:
        return {"error": str(exc)}