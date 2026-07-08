# Lumen — Binance Testnet LLM Trading Platform

A Python trading platform with two independent agents — a candlestick-based technical bot and a news-event bot — plus a web UI for monitoring and control.

> **Testnet only.** This platform never connects to Binance mainnet. Withdrawals are permanently disabled.

---

## Project status & history

This project began **without an integrated starting balance** — the bot determined BUY/SELL/HOLD but did not track cash or position against a known seed, so position sizing ran off whatever the exchange reported and no profit-and-loss could be measured.

A `Portfolio` ledger (single source of truth for cash + position, with persisted state, idempotent fills, and exchange reconciliation) was added later to fix this. As a result:

- **`records/trades_legacy_pre_ledger.csv`** — the original ~14-day testnet run (May–June 2026, 27 executed orders, all SELL). These trades **predate the ledger** and were not run against a tracked starting balance, so they validate end-to-end *execution* (orders placed, filled, logged) but **not** profit-and-loss. They are kept as a historical record, not as a performance claim.
- **`records/trades.csv`** — produced by ledger-anchored runs going forward, with a real starting balance set via `START_USDT` / `START_BTC`. This is the file to use for any balance- or P&L-related analysis.

A fully ledger-anchored testnet run is in progress to produce a clean trading log with measurable results.

**What's real vs. in progress:**

| Area | Status |
|---|---|
| Technical bot (indicators → LLM suggestion → rule filter → risk → order) | Working |
| Deterministic rule filter + risk checks | Working |
| Testnet order execution + audit logging | Working |
| Portfolio ledger (sizing, `can_afford`, reconcile, persisted state) — both entry points | Integrated |
| Daily loss limit (`MAX_DAILY_LOSS_PCT`) — equity-based, enforced from the ledger | Working |
| Stop-loss / take-profit exits (deterministic, pre-LLM) | Working |
| News agent fetcher | RSS (CoinDesk + CoinTelegraph by default; configurable) |
| Dashboard portfolio panel + technical bot decision feed | Working |
| CI (GitHub Actions, hermetic test suite) | Configured |
| LLM-strategy backtest | Not built (the included backtester uses a momentum rule, not the LLM) |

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
  ├── core/portfolio.py         Ledger: cash + position, fills, reconcile
  ├── risk/manager.py           Position sizing, daily-loss, max-positions
  ├── execution/trader.py       dry-run | paper | testnet order placement
  └── ui/app.py                 FastAPI dashboard (http://localhost:8000)

main.py                    (standalone CLI bot — same tick logic, no UI)
```

**The two agents are fully independent.** They share a data fetcher and executor but make no joint decisions. Signals from one never gate or trigger the other.

**Technical bot decision flow (every tick):**
0. Deterministic exit check — if the held position is beyond `STOP_LOSS_PCT` / `TAKE_PROFIT_PCT` from its average entry, sell it immediately (LLM not consulted)
1. Fetch OHLCV candles from Binance Testnet
2. Compute RSI, MACD, EMA, SMA
3. Ask LLM (Qwen via DashScope) for a BUY/SELL/HOLD *suggestion* (skipped → HOLD if no `DASHSCOPE_API_KEY`, e.g. in dry-run)
4. RuleFilter checks all deterministic rules — blocks the trade if any fail
5. RiskManager checks daily-loss limit and max-positions
6. If all gates pass: size the position **off the ledger balance**, verify funds with `can_afford`, and place the order
7. Apply the real fill to the ledger and log every decision to `records/trades.csv`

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

> **Zero-credential smoke test:** `python main.py --once` in the default `dry-run`
> mode runs end to end with an **empty `.env`** — no API keys required. It fetches
> public testnet candles, skips the LLM (→ HOLD) when no key is set, places no
> orders, and writes a decision row to `records/trades.csv`.

---

## Setup

### 1. Python 3.11+

```bash
python --version
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Get API keys

Which keys you need depends on the mode you run:

**Binance Testnet** (required for `testnet` mode only):
- `dry-run` and `paper` use **public** testnet market data and need no key.
- For `testnet`: visit https://testnet.binance.vision/, log in with GitHub, and generate API keys.

**DashScope / Qwen** (the technical bot LLM):
- **Required for `paper` and `testnet`** (the LLM signal is the strategy being validated).
- **Optional in `dry-run`** — with no key the LLM call is skipped and every tick defaults to HOLD.
- Get a key at https://dashscope.console.aliyun.com/ and set `DASHSCOPE_API_KEY`.

**News Agent LLM** (any OpenAI-compatible provider — optional):
- The News Agent works with any provider that speaks the OpenAI chat-completions API.
- Set `NEWS_LLM_API_KEY`, `NEWS_LLM_BASE_URL`, and `NEWS_LLM_MODEL` to match your choice.
- Leave these blank to start without the News Agent (its buttons will be disabled in the UI).

### 4. Configure `.env`

```bash
cp .env.example .env
# Edit .env and fill in your keys (dry-run needs none)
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
| `DASHSCOPE_API_KEY` | Qwen/DashScope key — required for `paper`/`testnet`; optional in `dry-run` | _(see above)_ |

**Portfolio ledger settings:**

| Variable | Description | Default |
|---|---|---|
| `START_USDT` | Starting cash balance the ledger is seeded with | `1000.0` |
| `START_BTC` | Starting base-asset balance the ledger is seeded with | `0.0` |
| `PORTFOLIO_STATE_FILE` | Where persisted ledger state is written | `records/portfolio.json` |
| `RECONCILE_EVERY_N_TICKS` | How often the ledger is reconciled against the exchange (testnet) | `10` |

> **Seeding the ledger for testnet:** on first run with no `portfolio.json`, the ledger is initialised from `START_USDT` / `START_BTC`. In `testnet` mode the bot reconciles against the real exchange balance on startup and **refuses to start if they disagree** beyond tolerance. So before a testnet run, set `START_USDT` / `START_BTC` to match your actual testnet account balance at launch. The state file is then authoritative; delete it to re-seed. In `dry-run` / `paper` the startup reconcile is skipped (no authoritative exchange balance to compare against).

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

> **Note:** this is a **momentum-rule** backtester for sanity-checking the data and execution path. It does **not** call the LLM, so it is *not* a backtest of the actual LLM-driven strategy. A true LLM-strategy backtest is not yet built.

Replay historical data without calling the LLM:

```bash
python -m backtest.engine --symbol BTC/USDT --days 90 --balance 10000
```

Results are printed to stdout and saved to `records/backtest_trades.csv`.

---

## Tests

```bash
pytest tests/ -v
```

All tests run without network access or real API keys (safe dummy credentials are seeded by `conftest.py`).

---

## Trading modes

| Mode | Data | Orders | Credentials | Use for |
|---|---|---|---|---|
| `dry-run` | Testnet candles (public) | None (logs only) | None | Safe testing / CI |
| `paper` | Testnet candles (public) | Simulated locally | DashScope | Strategy validation |
| `testnet` | Testnet candles | Real (testnet only) | DashScope + Binance | Final integration test |

---

## Records

Every technical bot decision is appended to `records/trades.csv`.

> **Source of truth:** the exact columns and order are defined by `_CSV_FIELDS` in `strategy/technical_runner.py`. Keep this table in sync with that definition — if they disagree, the code wins. (The legacy `trades_legacy_pre_ledger.csv` uses an older column naming.)

| Column | Description |
|---|---|
| `timestamp` | UTC ISO 8601 |
| `mode` | dry-run / paper / testnet |
| `symbol` | Trading pair |
| `side` | BUY / SELL / HOLD |
| `quantity` | Intended units (0 if blocked) |
| `price` | Market/decision price at decision time |
| `filled_qty` | Actual filled quantity from the exchange response |
| `avg_fill_price` | Actual average fill price (a decision-price estimate if the exchange returned none) |
| `fee` | Trade fee charged |
| `fee_currency` | Fee asset (`MULTI:...` when a fill spans multiple fee currencies) |
| `llm_confidence` | LLM confidence score 0–1 |
| `llm_reasoning` | One-sentence LLM rationale |
| `filter_passed` | True if all rules passed |
| `filter_reasons` | Why it was blocked (if any) |
| `order_id` | Exchange order ID (if placed) |

The CSV writer **strictly validates the header**: it initialises a new file, appends to a current-schema file, and **raises rather than guessing** on a legacy or unrecognised header. If you have an old-schema `trades.csv`, rename it (e.g. `trades_legacy_pre_ledger.csv`) before running so a fresh file is created.

Daily log files are written to `records/bot_YYYY-MM-DD.log`.

---

## News fetcher (RSS)

The News Agent fetches headlines from RSS/Atom feeds (`services/news_fetcher.py`, stdlib-only). Defaults to CoinDesk + CoinTelegraph; configure with `NEWS_RSS_FEEDS` (comma-separated URLs). A dead feed is skipped with a warning — the scan continues with whatever succeeded. Setting `NEWS_RSS_FEEDS=` (explicitly empty) falls back to the original no-op placeholder fetcher.

---

## Safety checklist

- [x] `set_sandbox_mode(True)` always enabled in `data/fetcher.py`
- [x] `withdraw()` raises `PermissionError` unconditionally
- [x] Secrets stored in `.env`, never logged
- [x] Mode validated against allowlist at startup
- [x] LLM output is one input to the filter, never the sole decision-maker
- [x] All risk checks are deterministic Python, not LLM-controlled
- [x] Mainnet API keys rejected at startup
- [x] Ledger reconciles against the exchange and halts on drift (testnet)
