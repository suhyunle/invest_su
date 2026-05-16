# invest-su 📊

A 24/7 financial news and macro economy AI agent that monitors markets, analyzes impact with LLM, and delivers real-time Slack alerts — **completely free to run**.

## What it does

- **Monitors** 13 RSS feeds (CNBC, WSJ, FT, MarketWatch, Korean financial media) every 15 minutes
- **Analyzes** high-impact news with Groq LLaMA 3.3 70B — sentiment, impact score, sector, second-order effects
- **Alerts** via Slack with structured Block Kit messages for impact score ≥ 4/5
- **4 Persona Panel** — each alert spawns a thread where four F1 driver personas debate the news:
  - 🐂 **Charles Leclerc** — Bull (finds the buying opportunity)
  - 🐻 **Kimi Antonelli** — Bear (finds the hidden risk)
  - 🏦 **Oscar Piastri** — Macro Strategist (rates, FX, global flows)
  - 📡 **Max Verstappen** — Position Scout (names specific tickers and assets)
- **You can reply** to the thread and the personas will respond in character
- **Morning brief** at 8am KST with macro snapshot + overnight news
- **Evening recap** at 4pm KST with market explanation
- **Weekly trend report** every Friday with keyword surge analysis
- **FRED macro data** — tracks 19 series (Fed Funds, CPI, PCE, yield curve, VIX, etc.)
- **Semantic deduplication** — fastembed local embeddings + pgvector cosine similarity

## Stack

| Layer | Tech | Cost |
|-------|------|------|
| LLM | Groq (LLaMA 3.3 70B + 3.1 8B) | Free |
| Embeddings | fastembed (local, paraphrase-multilingual-MiniLM) | Free |
| Database | Supabase PostgreSQL + pgvector | Free |
| Cache / Dedup | Upstash Redis | Free |
| Scheduler | APScheduler | — |
| Notifications | Slack SDK + Block Kit | Free |
| Macro Data | FRED API | Free |
| Hosting | Railway | ~$5/mo |

## Setup

### 1. Clone and install

```bash
git clone https://github.com/suhyunle/invest_su.git
cd invest_su
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Configure environment

```bash
cp .example .env
# Fill in all values in .env
```

Required API keys:
- **Groq** — [console.groq.com](https://console.groq.com) (free)
- **FRED** — [fred.stlouisfed.org/docs/api/api_key.html](https://fred.stlouisfed.org/docs/api/api_key.html) (free)
- **Supabase** — [supabase.com](https://supabase.com) (free tier)
- **Upstash Redis** — [upstash.com](https://upstash.com) (free tier)
- **Slack** — [api.slack.com/apps](https://api.slack.com/apps) (free)

### 3. Slack app scopes required

Bot Token Scopes: `chat:write`, `chat:write.customize`, `reactions:write`, `channels:history`

Enable **Socket Mode** and add `message.channels` to Event Subscriptions for persona chat replies.

### 4. Run

```bash
python main.py
```

## Slack alert format

```
🟢 [5/5] Fed signals two rate cuts in 2025
Summary in Korean...
─────────────────────────────────
Sector: Macro/Rates   Horizon: Short-term
Tickers: QQQ  TLT  GLD
Investment thesis / Second-order effects
Monitoring points
⚡ New info   Confidence: 82%   Impact: 🔥🔥🔥🔥🔥

  └─ Thread:
     Charles Leclerc 🐂  →  📈 Bull take...
     Kimi Antonelli  🐻  →  📉 Bear take...
     Oscar Piastri   🏦  →  🏦 Macro take...
     Max Verstappen  📡  →  📡 ✅ Long: NVDA, TSM / ❌ Short: TLT, DXY
```

## Architecture

```
RSS Feeds ──→ RSSCollector ──→ RuleBasedScorer ──→ DB
                                                    │
FRED API  ──→ FREDCollector ──→ MacroRepository    │
                                                    ▼
                              NewsAnalyzer (Groq) ←─┘
                                    │
                              PersonaAnalyzer ──→ Slack thread
                                    │
                              SlackNotifier ──→ #market-alert
                              SlackListener ←─ user replies
```

## Deployment (Railway)

Push to GitHub → connect repo in [railway.app](https://railway.app) → add environment variables → deploy. The `railway.toml` and `Procfile` are already configured.
