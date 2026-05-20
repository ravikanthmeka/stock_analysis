import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────
OPENAI_API_KEY        = os.getenv("OPENAI_API_KEY")
LLM_MODEL             = "gpt-4o"

# ── X / Twitter ───────────────────────────────────────────────────────
X_BEARER_TOKEN        = os.getenv("X_BEARER_TOKEN")
X_API_KEY             = os.getenv("X_API_KEY")
X_API_SECRET          = os.getenv("X_API_SECRET")
X_ACCESS_TOKEN        = os.getenv("X_ACCESS_TOKEN")
X_ACCESS_SECRET       = os.getenv("X_ACCESS_SECRET")

# ── Reuters / Refinitiv ───────────────────────────────────────────────
REUTERS_APP_KEY       = os.getenv("REUTERS_APP_KEY")
REUTERS_APP_SECRET    = os.getenv("REUTERS_APP_SECRET")
REUTERS_TOKEN_URL     = "https://api.refinitiv.com/auth/oauth2/v1/token"
REUTERS_NEWS_URL      = "https://api.refinitiv.com/data/news/v1/headlines"

# ---- Google News API ───────────────────────────────────────────────────────
NEWS_API_KEY     = os.getenv("NEWS_API_KEY")
NEWS_API_BASE_URL = "https://newsapi.org/v2/everything"

# ── Alpha Vantage ─────────────────────────────────────────────────────
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
ALPHA_VANTAGE_BASE_URL= "https://www.alphavantage.co/query"

# ── Tracked handles / topics / tickers ───────────────────────────────
TRACKED_HANDLES = [
    "elonmusk", "jimcramer", "chamath",
    "federalreserve", "WSJmarkets", "GoldmanSachs"
]

REUTERS_TOPICS = [
    "Stock Markets", "Economy", "Technology",
    "Energy", "Finance", "Healthcare", "EV", "Cryptocurrency"
]

INDUSTRY_STOCK_MAP: dict[str, list[str]] = {
    "tech":       ["AAPL", "MSFT", "NVDA", "GOOGL", "META"],
    "energy":     ["XOM", "CVX", "COP", "SLB"],
    "finance":    ["JPM", "BAC", "GS", "MS", "WFC"],
    "healthcare": ["JNJ", "UNH", "PFE", "ABBV"],
    "ev":         ["TSLA", "RIVN", "LCID", "NIO"],
    "crypto":     ["COIN", "MSTR", "MARA"],
}

# Sentiment thresholds
HIGH_CONVICTION_THRESHOLD = 0.40   # |score| above this triggers deep research
SCHEDULE_INTERVAL_MINUTES = 30
