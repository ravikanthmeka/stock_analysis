# 📈 Market Sentiment Intelligence System

An agentic AI pipeline that monitors social media and financial news in real-time,
analyzes market sentiment using FinBERT + GPT-4o, and produces institutional-grade
stock impact assessments — fully automated and self-orchestrating.

---

## 🧠 Architecture Overview
┌─────────────────────────────────────────────────────────────┐ │ LangGraph Pipeline │ │ │ │ ┌───────────┐ ┌───────────────┐ ┌─────────────────┐ │ │ │ FeedAgent │───▶│SentimentAgent │───▶│ ResearchAgent │ │ │ │ │ │ │ │ (conditional) │ │ │ │ Twitter │ │ FinBERT + │ │ Alpha Vantage │ │ │ │ Reuters │ │ GPT-4o enrich │ │ quote/overview │ │ │ └───────────┘ └───────────────┘ └────────┬────────┘ │ │ │ │ │ ┌─────────────────────────────┘ │ │ ▼ │ │ ┌──────────────┐ ┌─────────────┐ │ │ │ ImpactAgent │───▶│ ReportAgent │ │ │ │ │ │ │ │ │ │ GPT-4o synth │ │ Briefing + │ │ │ │ bull/bear/ │ │ Rich table │ │ │ │ neutral │ │ │ │ │ └──────────────┘ └─────────────┘ │ └─────────────────────────────────────────────────────────────┘

### Agents

| Agent | Role | Tools Used |
|---|---|---|
| **FeedAgent** | Dynamically decides which handles/topics to fetch | `fetch_tweets_batch`, `fetch_reuters_batch` |
| **SentimentAgent** | FinBERT scoring + GPT-4o macro enrichment | FinBERT (local), OpenAI API |
| **ResearchAgent** | Deep-dives high-conviction tickers _(conditional)_ | `get_stock_quote`, `get_company_overview`, `get_news_sentiment` |
| **ImpactAgent** | Synthesizes all signals into stock impact scores | OpenAI API |
| **ReportAgent** | Generates executive briefing + Rich terminal table | OpenAI API, Rich |

---

## 🗂️ Project Structure

┌─────────────────────────────────────────────────────────────┐ │ LangGraph Pipeline │ │ │ │ ┌───────────┐ ┌───────────────┐ ┌─────────────────┐ │ │ │ FeedAgent │───▶│SentimentAgent │───▶│ ResearchAgent │ │ │ │ │ │ │ │ (conditional) │ │ │ │ Twitter │ │ FinBERT + │ │ Alpha Vantage │ │ │ │ Reuters │ │ GPT-4o enrich │ │ quote/overview │ │ │ └───────────┘ └───────────────┘ └────────┬────────┘ │ │ │ │ │ ┌─────────────────────────────┘ │ │ ▼ │ │ ┌──────────────┐ ┌─────────────┐ │ │ │ ImpactAgent │───▶│ ReportAgent │ │ │ │ │ │ │ │ │ │ GPT-4o synth │ │ Briefing + │ │ │ │ bull/bear/ │ │ Rich table │ │ │ │ neutral │ │ │ │ │ └──────────────┘ └─────────────┘ │ └─────────────────────────────────────────────────────────────┘

---

## ⚙️ Prerequisites

- Python **3.10+**
- API keys for:
  - [OpenAI](https://platform.openai.com/api-keys) (GPT-4o)
  - [X / Twitter Developer Portal](https://developer.twitter.com/) (API v2, Basic tier minimum)
  - [Refinitiv / Reuters](https://developers.lseg.com/) (Eikon or Workspace API key)
  - [Alpha Vantage](https://www.alphavantage.co/support/#api-key) (free tier available)

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-org/market-sentiment-agent.git
cd market-sentiment-agent
```
### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```
### 3. Install dependencies

```bash
pip install -r requirements.txt
```
Note: First run will download the FinBERT model (~440 MB) from HuggingFace

### 4. Configure environment variables
```bash
cp .env.example .env
```
Edit the `.env` file to add your API keys:
```env
# OpenAI
OPENAI_API_KEY=sk-...

# X (Twitter) API v2
X_BEARER_TOKEN=AAAA...
X_API_KEY=...
X_API_SECRET=...
X_ACCESS_TOKEN=...
X_ACCESS_SECRET=...

# Reuters / Refinitiv
REUTERS_APP_KEY=...
REUTERS_APP_SECRET=...

# Alpha Vantage
ALPHA_VANTAGE_API_KEY=...
```
### 5. Run the pipeline

```bash
python main.py
```
The pipeline runs immediately on start, then repeats every 30 minutes.
<hr></hr>

##Sample Output
```━━━━━━━━━━━━━━━━━ Starting Agentic Pipeline Run ━━━━━━━━━━━━━━━━━

━━━━━━━━━━━━━━━━━ Market Sentiment Intelligence Report ━━━━━━━━━━━━

╭──────────────────────────────────────────────────────────────────╮
│  ## MARKET OVERVIEW                                              │
│  Mixed signals across tech and energy sectors...                 │
│                                                                  │
│  ## TOP OPPORTUNITIES                                            │
│  NVDA (+0.82 score, 91% confidence) — AI chip demand surge...   │
│                                                                  │
│  ## KEY RISKS                                                    │
│  XOM (−0.61 score, 78% confidence) — OPEC output concerns...    │
╰──────────────────────────────────────────────────────────────────╯

                 Real-Time Stock Impact Assessment
 Ticker  Industry     Price    Δ Score    Impact   Confidence  Horizon
 NVDA    tech        $875.30  +0.8200   BULLISH       91%     intraday
 TSLA    ev          $182.45  −0.5400   BEARISH       74%     short-term
 JPM     finance     $198.10  +0.1200   NEUTRAL       55%     medium-term
```
<hr></hr>

## Configuration and Customization
All configuration lives in config/settings.py:
### Tracked Data Sources
```python
# Twitter handles to monitor
TRACKED_HANDLES = [
    "elonmusk", "jimcramer", "chamath",
    "federalreserve", "WSJmarkets", "GoldmanSachs"
]

# Reuters topics to scan
REUTERS_TOPICS = [
    "Stock Markets", "Economy", "Technology",
    "Energy", "Finance", "Healthcare", "EV", "Cryptocurrency"
]
```
Industry → Ticker Mapping
```python
INDUSTRY_STOCK_MAP = {
    "tech":       ["AAPL", "MSFT", "NVDA", "GOOGL", "META"],
    "energy":     ["XOM", "CVX", "COP", "SLB"],
    "finance":    ["JPM", "BAC", "GS", "MS", "WFC"],
    "healthcare": ["JNJ", "UNH", "PFE", "ABBV"],
    "ev":         ["TSLA", "RIVN", "LCID", "NIO"],
    "crypto":     ["COIN", "MSTR", "MARA"],
}
```
### Key Thresholds
Setting
Default
Description
HIGH_CONVICTION_THRESHOLD
0.40
Minimum |score| to trigger ResearchAgent
SCHEDULE_INTERVAL_MINUTES
30
How often the pipeline auto-runs
<hr></hr>
## Agent Decision Logic

### FeedAgent
Autonomously selects which handles and topics are most market-relevant at runtime. Prioritizes: Fed > Goldman > Reuters > Cramer > others. Uses batch tools to minimize API rate limit exposure.  

### SentimentAgent
Runs every feed item through FinBERT (local, no API cost)
Extracts industries and tickers via keyword matching + $TICKER regex
Sends top 25 results to GPT-4o for macro event tagging and confidence adjustment
Flags tickers with |score| ≥ 0.40 for deep research

### ResearchAgent (conditional)
Only executes when high-conviction tickers exist — skipped otherwise to save API calls. Fetches quote, fundamentals, and Alpha Vantage sentiment per ticker.  
ImpactAgent
Applies weighted scoring:  
Reuters/Fed signals: 1.5× multiplier
Goldman signals: 1.3× multiplier
Contradicting AV sentiment: −20% confidence penalty
High volume + negative sentiment: bearish amplifier

### ReportAgent
Produces a structured executive briefing with 6 sections plus a color-coded Rich terminal table sorted by signal strength.  
<hr></hr>

## Dependencies
Package
Version
Purpose
langgraph
≥0.2.0,<0.3.0
Multi-agent graph orchestration
langchain
0.2.16
Agent/tool framework
langchain-openai
0.1.23
GPT-4o integration
langchain-core
0.2.38
Core abstractions
openai
1.40.0
OpenAI API client
transformers
4.44.0
FinBERT model
torch
2.2.2
FinBERT inference backend
tweepy
4.14.0
X/Twitter API v2
requests
2.32.0
Reuters/Alpha Vantage HTTP
rich
13.7.1
Terminal output formatting
schedule
1.2.2
30-minute run scheduler
pydantic
2.8.0
Data validation schemas
<hr></hr>

## Security Notes

Never commit .env — it is git-ignored by default
Rotate API keys regularly, especially X/Twitter credentials
Alpha Vantage free tier: 25 API requests/day — upgrade for production use
OpenAI costs: ~$0.02–0.05 per pipeline run depending on feed volume
<hr></hr>

## Roadmap

<input></input>Slack / email alert integration for high-confidence signals
<input></input>PostgreSQL persistence layer for trend analysis over time
<input></input>Streamlit dashboard for visual signal monitoring
<input></input>Support for SEC filing alerts (EDGAR RSS)
<input></input>Discord/Telegram bot output channel
<input></input>Backtesting module against historical price movements
<hr></hr>

## License
MIT License 