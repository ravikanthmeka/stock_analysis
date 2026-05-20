import requests
from datetime import datetime, timezone, timedelta
from langchain_core.tools import tool
from config.settings import NEWS_API_KEY, NEWS_API_BASE_URL
from models.schemas import FeedItem


def _news_api_get(params: dict) -> dict:
    params["apiKey"] = NEWS_API_KEY
    resp = requests.get(NEWS_API_BASE_URL, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


@tool
def fetch_google_news(query: str, max_results: int = 20) -> list[dict]:
    """
    Fetch recent news articles from Google News via NewsAPI for a given query.

    Args:
        query: Search query string (e.g. 'NVIDIA earnings', 'Federal Reserve rate').
        max_results: Maximum number of articles to return (default 20).
    """
    try:
        since = (datetime.now(timezone.utc) - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%S")
        data  = _news_api_get({
            "q":          query,
            "from":       since,
            "sortBy":     "publishedAt",
            "language":   "en",
            "pageSize":   max_results,
        })

        items: list[dict] = []
        for article in data.get("articles", []):
            content = f"{article.get('title', '')}. {article.get('description', '') or ''}"
            if not content.strip():
                continue
            items.append(FeedItem(
                source="google_news",
                handle_or_outlet=article.get("source", {}).get("name", "unknown"),
                content=content[:500],
                published_at=datetime.fromisoformat(
                    article["publishedAt"].replace("Z", "+00:00")
                ) if article.get("publishedAt") else datetime.now(timezone.utc),
                url=article.get("url"),
            ).model_dump(mode="json"))
        return items
    except Exception as exc:
        return [{"error": str(exc)}]


@tool
def fetch_google_news_batch(queries: list[str]) -> list[dict]:
    """
    Fetch Google News articles for multiple financial queries.

    Args:
        queries: List of search queries to fetch news for.
    """
    all_items: list[dict] = []
    for query in queries:
        results = fetch_google_news.invoke({"query": query})
        all_items.extend([r for r in results if "error" not in r])
    return all_items