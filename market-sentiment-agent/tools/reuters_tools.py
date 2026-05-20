import requests
from datetime import datetime, timezone
from langchain_core.tools import tool
from config.settings import (
    REUTERS_APP_KEY, REUTERS_APP_SECRET,
    REUTERS_TOKEN_URL, REUTERS_NEWS_URL
)
from models.schemas import FeedItem

_cached_token: dict = {}


def _get_bearer_token() -> str:
    """Fetch and cache a Refinitiv OAuth2 bearer token."""
    global _cached_token
    if _cached_token.get("token"):
        return _cached_token["token"]

    resp = requests.post(
        REUTERS_TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": REUTERS_APP_KEY,
            "client_secret": REUTERS_APP_SECRET,
            "scope": "trapi"
        },
        timeout=10
    )
    resp.raise_for_status()
    _cached_token["token"] = resp.json()["access_token"]
    return _cached_token["token"]


@tool
def fetch_reuters_headlines(topic: str, count: int = 20) -> list[dict]:
    """
    Fetch the latest Reuters/Refinitiv news headlines for a given topic.

    Args:
        topic: Market topic string e.g. 'Technology', 'Energy', 'Fed Policy'.
        count: Number of headlines to return (max 100).
    """
    try:
        token = _get_bearer_token()
        headers = {"Authorization": f"Bearer {token}"}
        params  = {"query": topic, "count": count, "dateFrom": "now-24h"}

        resp = requests.get(REUTERS_NEWS_URL, headers=headers, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        items = []
        for article in data.get("data", {}).get("headlines", []):
            item = FeedItem(
                source="reuters",
                handle_or_outlet="Reuters",
                content=article.get("headlineTitle", ""),
                published_at=datetime.fromisoformat(
                    article.get("versionCreated", datetime.now(timezone.utc).isoformat())
                ),
                url=article.get("storyId"),
                raw=article
            )
            items.append(item.model_dump(mode="json"))
        return items
    except Exception as exc:
        return [{"error": str(exc), "topic": topic}]


@tool
def fetch_reuters_batch(topics: list[str]) -> list[dict]:
    """
    Fetch Reuters headlines across multiple topics.

    Args:
        topics: List of topic strings to query.
    """
    all_items: list[dict] = []
    for topic in topics:
        all_items.extend(fetch_reuters_headlines.invoke({"topic": topic}))
    return all_items