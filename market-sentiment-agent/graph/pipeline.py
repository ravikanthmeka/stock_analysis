from langgraph.graph import StateGraph, END
from graph.state import PipelineState
from agents.feed_agent import feed_agent_node
from agents.sentiment_agent import sentiment_agent_node
from agents.research_agent import research_agent_node
from agents.impact_agent import impact_agent_node
from agents.report_agent import report_agent_node


def _should_skip_research(state: PipelineState) -> str:
    """Conditional edge: skip ResearchAgent if no tickers flagged."""
    return "research_agent" if state.get("tickers_to_research") else "impact_agent"


def build_pipeline() -> StateGraph:
    graph = StateGraph(PipelineState)

    # Register nodes
    graph.add_node("feed_agent",      feed_agent_node)
    graph.add_node("sentiment_agent", sentiment_agent_node)
    graph.add_node("research_agent",  research_agent_node)
    graph.add_node("impact_agent",    impact_agent_node)
    graph.add_node("report_agent",    report_agent_node)

    # Entry point
    graph.set_entry_point("feed_agent")

    # Linear edges
    graph.add_edge("feed_agent", "sentiment_agent")

    # Conditional: only run ResearchAgent if high-conviction tickers exist
    graph.add_conditional_edges(
        "sentiment_agent",
        _should_skip_research,
        {
            "research_agent": "research_agent",
            "impact_agent":   "impact_agent",
        }
    )

    graph.add_edge("research_agent", "impact_agent")
    graph.add_edge("impact_agent",   "report_agent")
    graph.add_edge("report_agent",   END)

    return graph.compile()