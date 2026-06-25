"""Simple vectorised backtest engine.

Replays historical OHLCV data, applies indicators + rule filter, and
computes simulated P&L without placing any real orders.

Usage (CLI):
    python -m backtest.engine --symbol BTC/USDT --days 90 --balance 10000

Usage (as library):
    engine = BacktestEngine(config)
    summary = engine.run(df)
"""

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

from indicators.technical import compute_all
from strategy.rule_filter import RuleFilter


class BacktestEngine:
    """Runs a vectorised backtest over historical OHLCV data."""

    def __init__(self, config, signal_fn=None) -> None:
        """
        Args:
            config:    Config object.
            signal_fn: Optional callable(snapshot: dict) -> {"signal": str}.
                       If None, a simple momentum heuristic is used (no LLM cost).
        """
        self._cfg = config
        self._signal_fn = signal_fn or _default_signal
        self._filter = RuleFilter(config)

    def run(self, df: pd.DataFrame, initial_balance: float = 10_000.0) -> dict:
        """
        Run the backtest.

        Args:
            df:              Raw OHLCV DataFrame.
            initial_balance: Starting paper balance in quote currency.

        Returns:
            Summary dict: final_balance, total_return_pct, num_trades, win_rate_pct,
                          trades (list of individual trade dicts).
        """
        df = compute_all(df, self._cfg)
        df = df.dropna(
            subset=["rsi", "macd_hist", f"ema_{self._cfg.ema_fast}"]
        )

        balance = initial_balance
        position_qty = 0.0
        entry_price = 0.0
        trades: list[dict] = []

        for i in range(1, len(df)):
            row = df.iloc[i]
            price = float(row["close"])
            window = df.iloc[: i + 1]

            snapshot = {
                "symbol": self._cfg.symbol,
                "current_price": price,
                "rsi_14": float(row.get("rsi", 50)),
                "macd_histogram": float(row.get("macd_hist", 0)),
                "ema_fast_vs_price": (
                    "above"
                    if price > float(row.get(f"ema_{self._cfg.ema_fast}", price))
                    else "below"
                ),
                "ema_slow_vs_price": (
                    "above"
                    if price > float(row.get(f"ema_{self._cfg.ema_slow}", price))
                    else "below"
                ),
            }

            llm_result = self._signal_fn(snapshot)
            signal = llm_result.get("signal", "HOLD")
            filter_result = self._filter.evaluate(window, signal)

            if not filter_result.allowed:
                continue

            if signal == "BUY" and position_qty == 0:
                qty = (balance * self._cfg.risk_pct) / price
                balance -= qty * price
                position_qty = qty
                entry_price = price
                trades.append(
                    {
                        "time": str(row.name),
                        "side": "BUY",
                        "price": round(price, 2),
                        "quantity": round(qty, 6),
                        "balance_after": round(balance, 2),
                        "pnl": None,
                    }
                )

            elif signal == "SELL" and position_qty > 0:
                proceeds = position_qty * price
                pnl = proceeds - position_qty * entry_price
                balance += proceeds
                trades.append(
                    {
                        "time": str(row.name),
                        "side": "SELL",
                        "price": round(price, 2),
                        "quantity": round(position_qty, 6),
                        "balance_after": round(balance, 2),
                        "pnl": round(pnl, 4),
                    }
                )
                position_qty = 0.0
                entry_price = 0.0

        # Mark-to-market any open position at the last close
        if position_qty > 0:
            last_price = float(df.iloc[-1]["close"])
            balance += position_qty * last_price

        completed = [t for t in trades if t["side"] == "SELL"]
        wins = [t for t in completed if (t["pnl"] or 0) > 0]
        total_return = (balance - initial_balance) / initial_balance

        summary = {
            "initial_balance": initial_balance,
            "final_balance": round(balance, 2),
            "total_return_pct": round(total_return * 100, 2),
            "num_trades": len(trades),
            "win_rate_pct": round(
                len(wins) / max(1, len(completed)) * 100, 1
            ),
            "trades": trades,
        }

        logger.info(
            f"Backtest: {summary['num_trades']} trades | "
            f"return={summary['total_return_pct']:.2f}% | "
            f"final={summary['final_balance']:.2f}"
        )
        return summary

    def save_trades_csv(
        self, summary: dict, path: str = "records/backtest_trades.csv"
    ) -> None:
        """Write the trade log to a CSV file."""
        trades = summary.get("trades", [])
        if not trades:
            logger.info("No trades — nothing to save.")
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        all_keys = ["time", "side", "price", "quantity", "balance_after", "pnl"]
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(trades)
        logger.info(f"Backtest trades saved → {path}")


def _default_signal(snapshot: dict) -> dict:
    """Simple momentum signal used when no LLM is provided."""
    rsi = snapshot.get("rsi_14", 50)
    macd = snapshot.get("macd_histogram", 0)
    ema_fast = snapshot.get("ema_fast_vs_price", "below")

    if rsi < 40 and macd > 0 and ema_fast == "above":
        return {"signal": "BUY"}
    if rsi > 60 and macd < 0 and ema_fast == "below":
        return {"signal": "SELL"}
    return {"signal": "HOLD"}


# ── CLI entry point ────────────────────────────────────────────────────────

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run a backtest on historical data")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--balance", type=float, default=10_000.0)
    args = parser.parse_args()

    # Import here to avoid circular dependency when used as a library
    from config import load_config  # noqa: PLC0415
    from data.fetcher import BinanceDataFetcher  # noqa: PLC0415

    import os
    os.environ.setdefault("TRADING_MODE", "dry-run")
    os.environ.setdefault("SYMBOL", args.symbol)
    os.environ.setdefault("TIMEFRAME", args.timeframe)
    # Backtest never constructs an LLMSignalGenerator — skip the key requirement.
    os.environ.setdefault("TECH_BOT_ENABLED", "false")

    cfg = load_config()
    fetcher = BinanceDataFetcher()

    limit = args.days * 24  # hourly candles
    logger.info(f"Fetching {limit} candles for {args.symbol} {args.timeframe}…")
    df = fetcher.fetch_ohlcv(args.symbol, args.timeframe, limit=limit)

    engine = BacktestEngine(cfg)
    summary = engine.run(df, initial_balance=args.balance)
    engine.save_trades_csv(summary)

    print(f"\nInitial balance : {summary['initial_balance']:.2f}")
    print(f"Final balance   : {summary['final_balance']:.2f}")
    print(f"Total return    : {summary['total_return_pct']:.2f}%")
    print(f"Trades          : {summary['num_trades']}")
    print(f"Win rate        : {summary['win_rate_pct']:.1f}%")


if __name__ == "__main__":
    _cli()
