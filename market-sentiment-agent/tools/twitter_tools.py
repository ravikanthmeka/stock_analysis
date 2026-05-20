import tweepy
from datetime import datetime, timezone
from langchain_core.tools import tool
from config.settings import (
    X_BEARER_TOKEN, X_API_KEY, X_API_SECRET,
    X_ACCESS_TOKEN, X_ACCESS_SECRET
)
from models.schemas import FeedItem


def _build_client() -> tweepy.Client:
    return tweepy.Client(
        bearer_token=X_BEARER_TOKEN,
        consumer_key=X_API_KEY,
        consumer_secret=X_API_SECRET,
        access_token=X_ACCESS_TOKEN,
        access_token_secret=X_ACCESS_SECRET,
        wait_on_rate_limit=True
    )


@tool
def fetch_tweets_for_handle(handle: str, max_results: int = 10) -> list[dict]:
    """
    Fetch the most recent tweets from a given X/Twitter handle.
    Returns a list of serialisable FeedItem dicts.

    Args:
        handle: Twitter username without the @ symbol.
        max_results: Number of tweets to retrieve (5-100).
    """
    client = _build_client()
    try:
        user_resp = client.get_user(username=handle)
        if not user_resp.data:
            return []
        user_id = user_resp.data.id

        tweets = client.get_users_tweets(
            id=user_id,
            max_results=max_results,
            tweet_fields=["created_at", "text"],
            exclude=["retweets", "replies"]
        )
        items = []
        if tweets.data:
            for tweet in tweets.data:
                item = FeedItem(
                    source="twitter",
                    handle_or_outlet=handle,
                    content=tweet.text,
                    published_at=tweet.created_at or datetime.now(timezone.utc),
                    url=f"https://x.com/{handle}/status/{tweet.id}",
                )
                items.append(item.model_dump(mode="json"))
        return items
    except Exception as exc:
        return [{"error": str(exc), "handle": handle}]


@tool
def fetch_tweets_batch(handles: list[str]) -> list[dict]:
    """
    Fetch tweets for multiple X/Twitter handles in one call.

    Args:
        handles: List of Twitter usernames to fetch.
    """
    all_items: list[dict] = []
    for handle in handles:
        all_items.extend(fetch_tweets_for_handle.invoke({"handle": handle}))
    return all_items