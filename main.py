"""Lumen — standalone technical trading bot entry point.

Usage:
    python main.py                       # uses .env settings
    python main.py --mode dry-run
    python main.py --mode paper
    python main.py --mode testnet
    python main.py --symbol ETH/USDT --timeframe 15m
    python main.py --once               # single tick then exit

Decision flow each tick:
    1. Fetch OHLCV + ticker
    2. Compute indicators
    3. Ask LLM for BUY/SELL/HOLD  (suggestion only)
    4. Run deterministic RuleFilter (must pass)
    5. Run RiskManager checks      (must pass)
    6. If allowed: size position + place order
    7. Log everything to records/trades.csv
"""

import argparse
import os
import signal
import sys
import time
from pathlib import Path

from loguru import logger

from config import load_config
from core.portfolio import (
    NegativeBalanceError,
    Portfolio,
    PortfolioReconciliationError,
)
from data.fetcher import BinanceDataFetcher
from execution.trader import OrderExecutor
from risk.manager import RiskManager
from strategy.llm_signal import LLMSignalGenerator
from strategy.rule_filter import RuleFilter
from strategy.technical_runner import run_once

# ── Graceful shutdown ──────────────────────────────────────────────────────
_running = True


def _on_shutdown(sig, _frame) -> None:
    global _running
    logger.info(f"Shutdown signal {sig} received — stopping after current tick…")
    _running = False


def _split_symbol(symbol: str) -> tuple:
    parts = str(symbol).split("/")
    if len(parts) == 2:
        return parts[0].upper(), parts[1].upper()
    return "BTC", "USDT"


def _exchange_balances(fetcher, base: str, quote: str) -> tuple:
    """Return (quote_total, base_total) from the exchange balance dict."""
    bal = fetcher.fetch_balance()

    def _tot(ccy: str) -> float:
        entry = bal.get(ccy) or {}
        return float(entry.get("total") or 0.0)

    return _tot(quote), _tot(base)


def _reconcile(portfolio, fetcher, cfg, ref_price: float) -> None:
    """Reconcile the ledger against the exchange. Testnet only — see .env.example.

    In dry-run/paper there is no authoritative exchange balance to compare
    against (simulated fills never move the real balance), so we skip.
    Raises PortfolioReconciliationError on drift (halt-and-alert).
    """
    if cfg.trading_mode != "testnet":
        return
    base, quote = _split_symbol(cfg.symbol)
    ex_usdt, ex_btc = _exchange_balances(fetcher, base, quote)
    portfolio.reconcile(ex_usdt, ex_btc, ref_price)


# ── Entry point ────────────────────────────────────────────────────────────

def main() -> None:
    # Signal handlers registered here, not at module level, so importing
    # this module from start_platform.py doesn't hijack uvicorn's handlers.
    signal.signal(signal.SIGINT, _on_shutdown)
    signal.signal(signal.SIGTERM, _on_shutdown)

    # Logging setup — inside main() so importing this module has no side effects.
    Path("records").mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(
        "records/bot_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="1 day",
        retention="7 days",
        encoding="utf-8",
    )

    parser = argparse.ArgumentParser(description="Lumen — Binance Testnet LLM Trading Bot")
    parser.add_argument(
        "--mode", choices=["dry-run", "paper", "testnet"], default=None,
        help="Override TRADING_MODE from .env"
    )
    parser.add_argument("--symbol", default=None, help="Trading pair, e.g. ETH/USDT")
    parser.add_argument("--timeframe", default=None, help="Candle timeframe, e.g. 15m")
    parser.add_argument(
        "--once", action="store_true", help="Run a single tick and exit"
    )
    args = parser.parse_args()

    if args.mode:
        os.environ["TRADING_MODE"] = args.mode
    if args.symbol:
        os.environ["SYMBOL"] = args.symbol
    if args.timeframe:
        os.environ["TIMEFRAME"] = args.timeframe

    try:
        cfg = load_config()
    except ValueError as exc:
        # Missing/invalid config (e.g. a key genuinely required for paper/testnet)
        # is a clean, expected failure — a clear message and exit, not a traceback.
        logger.error(f"Configuration error: {exc}")
        sys.exit(1)
    logger.info(cfg)

    fetcher = BinanceDataFetcher(cfg.api_key, cfg.secret)
    llm = LLMSignalGenerator(cfg)
    rule_filter = RuleFilter(cfg)
    risk = RiskManager(cfg)

    # Ledger — single source of truth for cash + position.
    base, quote = _split_symbol(cfg.symbol)
    portfolio = Portfolio.load_or_init(
        state_file=cfg.portfolio_state_file,
        start_usdt=cfg.start_usdt,
        start_btc=cfg.start_btc,
    )
    portfolio.base_ccy, portfolio.quote_ccy = base, quote
    executor = OrderExecutor(cfg, fetcher, portfolio=portfolio)

    # Startup reconcile — testnet only. Refuse to start on drift — a mismatch
    # means the ledger does not mirror the real account and trading would be wrong.
    # dry-run/paper skip this entirely (no authoritative exchange balance, and no
    # need to touch the network at startup).
    if cfg.trading_mode == "testnet":
        try:
            df0 = fetcher.fetch_ohlcv(cfg.symbol, cfg.timeframe, limit=1)
            _reconcile(portfolio, fetcher, cfg, float(df0.iloc[-1]["close"]))
        except PortfolioReconciliationError as exc:
            logger.error(f"Startup reconciliation failed — refusing to start: {exc}")
            logger.error(
                "Set START_USDT/START_BTC to your actual testnet balance, "
                "or delete the state file to re-seed."
            )
            sys.exit(1)

    if args.once:
        run_once(cfg, fetcher, llm, rule_filter, risk, executor, portfolio=portfolio)
        return

    tick = 0
    while _running:
        try:
            run_once(cfg, fetcher, llm, rule_filter, risk, executor, portfolio=portfolio)
            tick += 1
            if cfg.trading_mode == "testnet" and tick % cfg.reconcile_every_n_ticks == 0:
                df_r = fetcher.fetch_ohlcv(cfg.symbol, cfg.timeframe, limit=1)
                _reconcile(portfolio, fetcher, cfg, float(df_r.iloc[-1]["close"]))
        except (NegativeBalanceError, PortfolioReconciliationError) as exc:
            # Ledger-integrity failure — pause-and-alert. Stop the loop so the
            # operator can inspect; do NOT keep trading on an untrusted ledger.
            logger.error(f"LEDGER INTEGRITY FAILURE — halting loop: {exc}")
            break
        except KeyboardInterrupt:
            break
        except Exception as exc:
            logger.error(f"Unhandled error in tick: {exc}", exc_info=True)

        if not _running:
            break

        logger.info(f"Sleeping {cfg.loop_interval_seconds}s until next tick…")
        for _ in range(cfg.loop_interval_seconds):
            if not _running:
                break
            time.sleep(1)

    logger.info("Bot stopped cleanly.")


if __name__ == "__main__":
    main()
