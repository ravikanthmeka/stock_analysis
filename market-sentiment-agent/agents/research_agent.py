from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from config.settings import LLM_MODEL
from tools.alphavantage_tools import (
    get_stock_quote,
    get_company_overview,
    get_news_sentiment,
    get_top_gainers_losers,
)
from graph.state import PipelineState
from models.schemas import AgentMessage

llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

TOOLS = [get_stock_quote, get_company_overview, get_news_sentiment, get_top_gainers_losers]

SYSTEM_PROMPT = """
You are a quantitative research analyst with access to live market data tools.

For each ticker provided:
1. Fetch the current quote (price, volume, change %)
2. Fetch the company overview (sector, industry, fundamentals)
3. Fetch the Alpha Vantage news sentiment score

Additionally, always fetch today's top gainers/losers once to capture broad momentum.

After gathering data, identify:
- Any contradictions between social sentiment and AV sentiment
- Tickers showing unusual volume that may amplify the sentiment signal
- Sector-level patterns if multiple tickers in same industry are affected
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", (
        "Research these tickers: {tickers}\n\n"
        "Fetch quote, overview and AV sentiment for each. "
        "Also fetch today's top gainers/losers for market context."
    )),
    ("placeholder", "{agent_scratchpad}"),
])


def research_agent_node(state: PipelineState) -> dict:
    tickers = state.get("tickers_to_research", [])

    if not tickers:
        msg = AgentMessage(agent="ResearchAgent", content="No high-conviction tickers to research.")
        return {"stock_data": {}, "messages": [msg]}

    agent    = create_tool_calling_agent(llm, TOOLS, PROMPT)
    executor = AgentExecutor(agent=agent, tools=TOOLS, verbose=True, max_iterations=20)
    result   = executor.invoke({"tickers": tickers})

    # Organise tool outputs by ticker
    stock_data: dict[str, dict] = {}
    for step in result.get("intermediate_steps", []):
        tool_name   = step[0].tool
        tool_output = step[1]

        if not isinstance(tool_output, dict) or "error" in tool_output:
            continue

        ticker = tool_output.get("ticker")
        if ticker:
            if ticker not in stock_data:
                stock_data[ticker] = {}
            stock_data[ticker][tool_name] = tool_output
        elif tool_name == "get_top_gainers_losers":
            stock_data["__market_context__"] = tool_output

    msg = AgentMessage(
        agent="ResearchAgent",
        content=f"Gathered market data for {len(stock_data)} tickers: {list(stock_data.keys())}"
    )
    return {"stock_data": stock_data, "messages": [msg]}