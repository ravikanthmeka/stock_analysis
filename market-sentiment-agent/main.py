import schedule
import time
from rich.console import Console
from graph.pipeline import build_pipeline

console  = Console()
pipeline = build_pipeline()

INITIAL_STATE = {
    "feed_items":          [],
    "sentiments":          [],
    "tickers_to_research": [],
    "stock_data":          {},
    "impacts":             [],
    "report":              "",
    "messages":            [],
}


def run_pipeline() -> None:
    console.rule("[bold green] Starting Agentic Pipeline Run ")
    try:
        final_state = pipeline.invoke(INITIAL_STATE)
        console.rule("[bold green] Pipeline Complete ")
        console.print(
            f"[dim]Processed {len(final_state['feed_items'])} feed items → "
            f"{len(final_state['sentiments'])} sentiments → "
            f"{len(final_state['impacts'])} stock impacts[/dim]"
        )
    except Exception as exc:
        console.print_exception()
        console.print(f"[bold red]Pipeline failed: {exc}[/bold red]")


if __name__ == "__main__":
    # Run immediately on start
    run_pipeline()

    # Then schedule every 30 minutes
    schedule.every(30).minutes.do(run_pipeline)
    console.print("[dim]Scheduler active — running every 30 minutes. Ctrl+C to stop.[/dim]")

    while True:
        schedule.run_pending()
        time.sleep(60)