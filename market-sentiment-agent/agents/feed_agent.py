from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from config.settings import LLM_MODEL, TRACKED_HANDLES, REUTERS_TOPICS
from tools.twitter_tools import fetch_tweets_for_handle, fetch_tweets_batch
from tools.reuters_tools import fetch_reuters_headlines, fetch_reuters_batch
from tools.google_news_tools import fetch_google_news, fetch_google_news_batch
from graph.state import PipelineState
from models.schemas import AgentMessage

llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

TOOLS = [
    fetch_tweets_for_handle,
    fetch_tweets_batch,
    fetch_reuters_headlines,
    fetch_reuters_batch,
    fetch_google_news,
    fetch_google_news_batch,
]

SYSTEM_PROMPT = """
You are a senior financial feed curator for an institutional trading desk.

Your job is to dynamically decide WHICH Twitter handles and Reuters topics
to pull based on current market relevance, then fetch that data using your tools.

Available Twitter handles:
{handles}

Available Reuters topics:
{topics}

Rules:
- Always fetch from at least 3 Twitter handles
- Always fetch from at least 4 Reuters topics
- Use fetch_google_news_batch for trending tickers and macro queries
- Suggested queries: ticker names, "Fed rate decision", "earnings beat", sector names
- If market volatility is high (infer from topic relevance), fetch more broadly
- Prefer handles with highest market-moving potential (Fed > Goldman > Cramer > others)
- Use batch tools where possible to minimize API calls
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", (
        "Current time: {current_time}.\n"
        "Fetch the most market-relevant feeds right now. "
        "Dynamically choose which handles and topics are most important today."
    )),
    ("placeholder", "{agent_scratchpad}"),
])


def feed_agent_node(state: PipelineState) -> dict:
    from datetime import datetime

    agent    = create_tool_calling_agent(llm, TOOLS, PROMPT)
    executor = AgentExecutor(agent=agent, tools=TOOLS, verbose=True, max_iterations=8)

    result = executor.invoke({
        "handles":      TRACKED_HANDLES,
        "topics":       REUTERS_TOPICS,
        "current_time": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    })

    # Collect all tool outputs from intermediate steps
    all_items: list[dict] = []
    for step in result.get("intermediate_steps", []):
        tool_output = step[1]
        if isinstance(tool_output, list):
            all_items.extend([i for i in tool_output if isinstance(i, dict) and "error" not in i])

    msg = AgentMessage(
        agent="FeedAgent",
        content=f"Collected {len(all_items)} feed items from Twitter and Reuters."
    )
    return {"feed_items": all_items, "messages": [msg]}