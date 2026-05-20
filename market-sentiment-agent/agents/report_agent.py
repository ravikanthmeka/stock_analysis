import json
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from config.settings import LLM_MODEL
from graph.state import PipelineState
from models.schemas import AgentMessage

llm     = ChatOpenAI(model=LLM_MODEL, temperature=0.2)
console = Console()

REPORT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a chief market strategist writing a real-time intelligence briefing "
        "for institutional portfolio managers. Be concise, data-driven and actionable."
    )),
    ("human", (
        "Timestamp: {timestamp}\n\n"
        "Impact Analysis:\n{impacts}\n\n"
        "Top Sentiment Signals:\n{top_sentiments}\n\n"
        "Agent Activity Log:\n{agent_log}\n\n"
        "Write a structured briefing with these exact sections:\n"
        "## MARKET OVERVIEW\n"
        "## TOP OPPORTUNITIES  (bullish, high confidence)\n"
        "## KEY RISKS  (bearish, high confidence)\n"
        "## INDUSTRY TRENDS  (sector patterns)\n"
        "## WATCH LIST  (neutral but volatile / conflicting signals)\n"
        "## RECOMMENDED ACTIONS  (3-5 specific, actionable items)\n"
    )),
])


def _render_impact_table(impacts: list[dict]) -> None:
    table = Table(
        title="[bold]Real-Time Stock Impact Assessment[/bold]",
        show_header=True, header_style="bold cyan"
    )
    table.add_column("Ticker",    style="cyan bold", width=8)
    table.add_column("Industry",  width=14)
    table.add_column("Price",     justify="right", width=10)
    table.add_column("Δ Score",   justify="right", width=10)
    table.add_column("Impact",    justify="center", width=10)
    table.add_column("Confidence",justify="right", width=12)
    table.add_column("Horizon",   width=12)
    table.add_column("Key Driver",width=30)

    sorted_impacts = sorted(impacts, key=lambda x: abs(x.get("sentiment_score", 0)), reverse=True)

    for impact in sorted_impacts:
        pred = impact.get("predicted_impact", "neutral")
        color = "green" if pred == "bullish" else "red" if pred == "bearish" else "dim white"
        drivers = "; ".join(impact.get("key_drivers", [])[:2])

        table.add_row(
            impact.get("ticker", ""),
            impact.get("industry", ""),
            f"${impact.get('current_price', 0):.2f}",
            f"{impact.get('sentiment_score', 0):+.4f}",
            Text(pred.upper(), style=color),
            f"{impact.get('confidence', 0):.0%}",
            impact.get("time_horizon", ""),
            drivers,
        )
    console.print(table)


def report_agent_node(state: PipelineState) -> dict:
    top_sentiments = sorted(
        state["sentiments"], key=lambda x: abs(x.get("score", 0)), reverse=True
    )[:10]

    agent_log = "\n".join(
        f"[{m.agent}] {m.content}" for m in state["messages"]
    )

    chain  = REPORT_PROMPT | llm
    report = chain.invoke({
        "timestamp":     datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "impacts":       json.dumps(state["impacts"], default=str),
        "top_sentiments":json.dumps(top_sentiments, default=str),
        "agent_log":     agent_log,
    })

    console.rule("[bold cyan] Market Sentiment Intelligence Report ")
    console.print(Panel(report.content, border_style="cyan", padding=(1, 2)))
    console.print()
    _render_impact_table(state["impacts"])

    msg = AgentMessage(
        agent="ReportAgent",
        content="Executive briefing and impact table rendered successfully."
    )
    return {"report": report.content, "messages": [msg]}