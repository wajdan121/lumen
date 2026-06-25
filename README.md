# Lumen — Binance Testnet LLM Trading Platform

A Python trading platform with two independent agents — a candlestick-based technical bot and a news-event bot — plus a web UI for monitoring and control.

> **Testnet only.** This platform never connects to Binance mainnet. Withdrawals are permanently disabled.

---

## Architecture

```
start_platform.py          (multi-agent platform + UI)
  │
  ├── agents/news_agent.py      News event scanner (interval-based)
  ├── services/trade_pipeline.py  News signal → safety checks → order
  │
  ├── strategy/technical_runner.py  Core tick logic (shared)
  │   ├── indicators/technical.py     RSI, MACD, EMA, SMA
  │   ├── strategy/llm_signal.py      DashScope/Qwen → BUY/SELL/HOLD
  │   └── strategy/rule_filter.py     Deterministic gate (all rules must pass)
  │
  ├── risk/manager.py           Position sizing, daily-loss, max-positions
  ├── execution/trader.py       dry-run | paper | testnet order placement
  └── ui/app.py                 FastAPI dashboard (http://localhost:8000)

main.py                    (standalone CLI bot — same tick logic, no UI)
```

**The two agents are fully independent.** They share a data fetcher and executor but make no joint decisions. Signals from one never gate or trigger the other.

**Technical bot decision flow (every tick):**
1. Fetch OHLCV candles from Binance Testnet
2. Compute RSI, MACD, EMA, SMA
3. Ask LLM (Qwen via DashScope) for a BUY/SELL/HOLD *suggestion*
4. RuleFilter checks all deterministic rules — blocks the trade if any fail
5. RiskManager checks daily-loss limit and max-positions
6. If all gates pass: size the position and place the order
7. Log every decision to `records/trades.csv`

**News agent decision flow (every scan interval):**
1. Fetch recent headlines (placeholder — wire in your own fetcher)
2. Ask LLM to analyse sentiment and extract a directional signal
3. Apply safety checks (confidence threshold, daily limit, cooldown)
4. Optionally request manual Telegram confirmation
5. Route through `NewsTradePipeline` for execution

---

## Running the platform

```bash
# Multi-agent platform + web UI
python start_platform.py

# Standalone technical bot only (no UI, no news agent)
python main.py --once       # single tick
python main.py --mode paper # continuous loop
```

Press `Ctrl+C` for a clean shutdown.

---

## Setup

### 1. Python 3.11+

```bash
python --version
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get API keys

**Binance Testnet** (always required):
- Visit https://testnet.binance.vision/
- Log in with GitHub and generate API keys

**DashScope / Qwen** (required when `TECH_BOT_ENABLED=true`):
- Visit https://dashscope.console.aliyun.com/
- Create an API key and set `DASHSCOPE_API_KEY`

**News Agent LLM** (any OpenAI-compatible provider — optional):
- The News Agent works with any provider that speaks the OpenAI chat-completions API.
- Set `NEWS_LLM_API_KEY`, `NEWS_LLM_BASE_URL`, and `NEWS_LLM_MODEL` to match your choice.
- Leave these blank to start without the News Agent (its buttons will be disabled in the UI).

### 4. Configure `.env`

```bash
cp .env.example .env
# Edit .env and fill in your keys
```

**Core settings:**

| Variable | Description | Default |
|---|---|---|
| `TRADING_MODE` | `dry-run` / `paper` / `testnet` | `dry-run` |
| `SYMBOL` | Trading pair | `BTC/USDT` |
| `TIMEFRAME` | Candle timeframe | `1h` |
| `RISK_PCT` | Fraction of balance per trade | `0.02` |
| `MAX_DAILY_LOSS_PCT` | Stop trading after this daily loss | `0.05` |
| `TECH_BOT_ENABLED` | Set `false` to run news-only | `true` |
| `DASHSCOPE_API_KEY` | Qwen/DashScope key (technical bot LLM) | _(required if enabled)_ |

**News Agent settings (optional):**

| Variable | Description | Default |
|---|---|---|
| `NEWS_AGENT_ENABLED` | Set to `false` to disable entirely | `true` |
| `NEWS_LLM_API_KEY` | API key for your chosen provider | _(required if enabled)_ |
| `NEWS_LLM_BASE_URL` | Provider base URL | `https://api.openai.com/v1` |
| `NEWS_LLM_MODEL` | Model name | `gpt-4o-mini` |
| `NEWS_LLM_TIMEOUT` | Request timeout in seconds | `60` |

**Provider examples for the News Agent:**

```bash
# OpenAI
NEWS_LLM_API_KEY=sk-...
NEWS_LLM_BASE_URL=https://api.openai.com/v1
NEWS_LLM_MODEL=gpt-4o-mini

# xAI Grok
NEWS_LLM_API_KEY=xai-...
NEWS_LLM_BASE_URL=https://api.x.ai/v1
NEWS_LLM_MODEL=grok-3-mini-fast

# Mistral
NEWS_LLM_API_KEY=...
NEWS_LLM_BASE_URL=https://api.mistral.ai/v1
NEWS_LLM_MODEL=mistral-small-latest

# Ollama (local, no key needed)
NEWS_LLM_API_KEY=ollama
NEWS_LLM_BASE_URL=http://localhost:11434/v1
NEWS_LLM_MODEL=llama3
```

---

## Backtest

Replay historical data without calling the LLM (uses a simple momentum rule):

```bash
python -m backtest.engine --symbol BTC/USDT --days 90 --balance 10000
```

Results are printed to stdout and saved to `records/backtest_trades.csv`.

---

## Tests

```bash
pytest tests/ -v
```

All tests run without network access or real API keys.

---

## Trading modes

| Mode | Data | Orders | Use for |
|---|---|---|---|
| `dry-run` | Testnet candles | None (logs only) | Safe testing / CI |
| `paper` | Testnet candles | Simulated locally | Strategy validation |
| `testnet` | Testnet candles | Real (testnet only) | Final integration test |

---

## Records

Every technical bot decision is appended to `records/trades.csv`:

| Column | Description |
|---|---|
| `timestamp` | UTC ISO 8601 |
| `mode` | dry-run / paper / testnet |
| `symbol` | Trading pair |
| `side` | BUY / SELL / HOLD |
| `quantity` | Units traded (0 if blocked) |
| `price` | Market price at decision time |
| `llm_confidence` | LLM confidence score 0–1 |
| `llm_reasoning` | One-sentence LLM rationale |
| `filter_passed` | True if all rules passed |
| `filter_reasons` | Why it was blocked (if any) |
| `order_id` | Exchange order ID (if placed) |

Daily log files are written to `records/bot_YYYY-MM-DD.log`.

---

## News fetcher (placeholder)

`agents/news_agent.py` ships with a placeholder news fetcher that returns an empty list. To activate the News Agent, replace `_default_news_fetcher` with a real implementation that returns a list of headline strings. Any RSS feed, news API, or scraper works — the agent only needs strings.

---

## Safety checklist

- [x] `set_sandbox_mode(True)` always enabled in `data/fetcher.py`
- [x] `withdraw()` raises `PermissionError` unconditionally
- [x] Secrets stored in `.env`, never logged
- [x] Mode validated against allowlist at startup
- [x] LLM output is one input to the filter, never the sole decision-maker
- [x] All risk checks are deterministic Python, not LLM-controlled
- [x] Mainnet API keys rejected at startup
