import json
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from config.settings import LLM_MODEL
from graph.state import PipelineState
from models.schemas import AgentMessage

llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

IMPACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a senior portfolio strategist synthesizing social media sentiment, "
        "news signals and live market data into precise stock impact assessments.\n\n"
        "Scoring rules:\n"
        "  - Source credibility weight: Reuters/Fed=1.5x, Goldman=1.3x, others=1.0x\n"
        "  - Macro events amplify industry-wide impact\n"
        "  - High AV volume + negative social = bearish amplifier\n"
        "  - Contradicting AV sentiment reduces confidence by 20%\n\n"
        "Return ONLY a valid JSON array — no markdown."
    )),
    ("human", (
        "Social Sentiment Signals (top 30 by |score|):\n{sentiments}\n\n"
        "Live Stock Data:\n{stock_data}\n\n"
        "Market Context (gainers/losers):\n{market_context}\n\n"
        "For every ticker that has at least one sentiment signal, return:\n"
        "{{\n"
        '  "ticker": str,\n'
        '  "industry": str,\n'
        '  "current_price": float,\n'
        '  "sentiment_score": float,   // weighted average -1 to +1\n'
        '  "predicted_impact": str,    // "bullish" | "bearish" | "neutral"\n'
        '  "confidence": float,        // 0.0 to 1.0\n'
        '  "time_horizon": str,        // "intraday" | "short-term" | "medium-term"\n'
        '  "key_drivers": [str],\n'
        '  "risk_factors": [str],\n'
        '  "industry_impact_summary": str\n'
        "}}"
    )),
])


def impact_agent_node(state: PipelineState) -> dict:
    # Sort sentiments by absolute score, take top 30
    top_sentiments = sorted(
        state["sentiments"], key=lambda x: abs(x.get("score", 0)), reverse=True
    )[:30]

    market_context = state["stock_data"].get("__market_context__", {})
    filtered_stock_data = {k: v for k, v in state["stock_data"].items()
                           if k != "__market_context__"}

    chain   = IMPACT_PROMPT | llm | JsonOutputParser()
    impacts = chain.invoke({
        "sentiments":      json.dumps(top_sentiments, default=str),
        "stock_data":      json.dumps(filtered_stock_data, default=str),
        "market_context":  json.dumps(market_context, default=str),
    })

    msg = AgentMessage(
        agent="ImpactAgent",
        content=(
            f"Generated impact assessments for {len(impacts)} tickers. "
            f"Bullish: {sum(1 for i in impacts if i.get('predicted_impact')=='bullish')}, "
            f"Bearish: {sum(1 for i in impacts if i.get('predicted_impact')=='bearish')}, "
            f"Neutral: {sum(1 for i in impacts if i.get('predicted_impact')=='neutral')}"
        )
    )
    return {"impacts": impacts, "messages": [msg]}