"""Core technical trading loop — importable without side effects.

Contains run_once() and the trade decision logger.
Used by both main.py (standalone CLI) and start_platform.py (platform mode).
"""

import csv
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from core.portfolio import (
    NegativeBalanceError,
    PortfolioReconciliationError,
    clip_quantity,
)
from indicators.technical import compute_all
from strategy.llm_signal import build_market_snapshot

TRADE_LOG = "records/trades.csv"
SHADOW_LOG = "records/shadow_trades.csv"

_SHADOW_FIELDS = [
    "timestamp", "variant", "symbol", "llm_signal", "allowed",
    "reasons", "price", "rsi", "macd_hist", "ema_fast_val",
]

# Current schema — includes the REAL fill data normalized by the executor.
_CSV_FIELDS = [
    "timestamp", "mode", "symbol", "side",
    "quantity", "price",
    "filled_qty", "avg_fill_price", "fee", "fee_currency",
    "llm_confidence", "llm_reasoning",
    "filter_passed", "filter_reasons",
    "order_id",
]

# Pre-ledger schema. Recognized so we can refuse it with clear guidance rather
# than silently appending mismatched rows.
_LEGACY_CSV_FIELDS = [
    "timestamp", "mode", "symbol", "side",
    "quantity", "price",
    "llm_confidence", "llm_reasoning",
    "filter_passed", "filter_reasons",
    "order_id",
]


class CsvSchemaError(RuntimeError):
    """Raised when trades.csv has a missing or unrecognized header.

    We refuse to guess a column layout: a wrong guess silently misaligns every
    row downstream.
    """


def _validate_or_init_header(path: str) -> None:
    """Ensure the trades.csv header is the current schema, or raise.

    - absent/empty file → write the current header.
    - current schema    → ok.
    - known legacy       → raise with migration guidance.
    - anything else      → raise (never guess a layout).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if not p.exists() or p.stat().st_size == 0:
        with open(p, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=_CSV_FIELDS).writeheader()
        return

    with open(p, "r", newline="", encoding="utf-8") as fh:
        first_line = fh.readline().rstrip("\r\n")
    header = next(csv.reader([first_line])) if first_line else []

    if header == _CSV_FIELDS:
        return
    if header == _LEGACY_CSV_FIELDS:
        raise CsvSchemaError(
            f"{path} uses the LEGACY trades.csv schema (no fill columns). "
            f"Refusing to append new-schema rows — it would misalign every column. "
            f"Run the migration (scripts/rebuild_portfolio.py) to seed the ledger, "
            f"then rename or remove the old file so a fresh new-schema file is created."
        )
    raise CsvSchemaError(
        f"{path} has an unrecognized header — neither the current schema nor the "
        f"known legacy schema. Refusing to guess a layout (a wrong guess silently "
        f"misaligns every row). Inspect and rename/remove the file. Found: {header}"
    )


def _append_decision(row: dict) -> None:
    _validate_or_init_header(TRADE_LOG)
    with open(TRADE_LOG, "a", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=_CSV_FIELDS, extrasaction="ignore").writerow(row)


def _shadow_append_rows(rows: list[dict]) -> None:
    """Append shadow-mode filter results to the shadow trades CSV."""
    p = Path(SHADOW_LOG)
    write_header = not p.exists() or p.stat().st_size == 0
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(SHADOW_LOG, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_SHADOW_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for row in rows:
            w.writerow(row)


def _size_with_portfolio(side, price, risk, portfolio, fetcher, cfg):
    """Size an order off the ledger's tracked balance and apply lot filters.

    Returns (quantity, skip_reason). quantity == 0 with a reason means the tick
    should be skipped (logged), never crashed.
    """
    side_u = side.upper()
    if side_u == "SELL" and float(portfolio.btc) <= 0:
        return 0.0, "no BTC position to sell"

    # Notional is sized off the ledger's USDT (the anchored balance), not the
    # exchange artifact. A SELL is additionally capped at the BTC actually held.
    sized = risk.calculate_position_size(float(portfolio.usdt), price)
    if side_u == "SELL":
        sized = min(sized, float(portfolio.btc))

    filters: dict = {}
    try:
        filters = fetcher.get_market_filters(cfg.symbol) or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Market filters unavailable, skipping lot clip: {exc}")

    clipped, reason = clip_quantity(sized, price, filters)
    if reason:
        return 0.0, reason
    return float(clipped), ""


def _notify_decision(on_decision, decision: dict) -> None:
    """Invoke the optional per-tick decision callback.

    A callback failure must never fail the tick — the trade already happened
    and is logged to CSV; the callback is observability only.
    """
    if on_decision is None:
        return
    try:
        on_decision(decision)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"on_decision callback failed (ignored): {exc}")


def _check_exit(cfg, portfolio, price):
    """Deterministic SL/TP check against the position's average entry price.

    Returns "stop-loss" / "take-profit" / None. getattr-with-0 keeps
    portfolio-like and cfg-like test stubs valid (0 = disabled).
    """
    if portfolio is None:
        return None
    sl = float(getattr(cfg, "stop_loss_pct", 0.0) or 0.0)
    tp = float(getattr(cfg, "take_profit_pct", 0.0) or 0.0)
    if sl <= 0 and tp <= 0:
        return None
    btc = getattr(portfolio, "btc", None)
    entry = getattr(portfolio, "entry_price", None)
    if btc is None or float(btc) <= 0 or entry is None:
        return None
    entry_f = float(entry)
    if entry_f <= 0:
        return None
    if sl > 0 and price <= entry_f * (1 - sl):
        return "stop-loss"
    if tp > 0 and price >= entry_f * (1 + tp):
        return "take-profit"
    return None


def run_once(cfg, fetcher, llm, rule_filter, risk, executor, portfolio=None,
             on_decision=None) -> None:
    """Execute one full technical trading decision cycle.

    When `portfolio` is provided, position sizing reads from the ledger and
    `can_afford` gates the order; ledger-integrity errors propagate to the loop's
    pause-and-alert handling. When it is None, the legacy sizing path is used.

    `on_decision`, when provided, is called once per tick with a dict of the
    decision (timestamp, side, price, quantity, llm fields, filter outcome,
    order_id, fill). Used by the platform to feed the dashboard; the standalone
    bot passes nothing. Callback failures never fail the tick.

    Deterministic SL/TP exits preempt the LLM: if the held position has moved
    beyond STOP_LOSS_PCT / TAKE_PROFIT_PCT from its average entry, the full
    position is sold immediately — bypassing the LLM, the rule filter, and
    risk.can_trade (a risk-REDUCING exit must not be blocked by the daily-loss
    limit it may itself have triggered). One action per tick.
    """
    logger.info(
        f"── Tick ── {cfg.symbol} {cfg.timeframe} mode={cfg.trading_mode}"
    )

    # 1. Fetch market data
    df = fetcher.fetch_ohlcv(cfg.symbol, cfg.timeframe, limit=cfg.candle_limit)

    if cfg.trading_mode == "dry-run":
        ticker: dict = {"last": float(df.iloc[-1]["close"]), "percentage": 0.0}
    else:
        try:
            ticker = fetcher.fetch_ticker(cfg.symbol)
        except Exception as exc:
            logger.warning(f"Ticker fetch failed, using last close: {exc}")
            ticker = {"last": float(df.iloc[-1]["close"]), "percentage": 0.0}

    price = float(ticker.get("last", df.iloc[-1]["close"]))

    # 1b. Deterministic exit check — BEFORE the LLM. Ledger errors from the
    # exit order propagate to the loop's pause-and-alert handling; transient
    # order errors propagate too and the still-tripped exit retries next tick.
    exit_reason = _check_exit(cfg, portfolio, price)
    if exit_reason is not None:
        entry_before = portfolio.entry_price  # capture — the fill clears it
        filters: dict = {}
        try:
            filters = fetcher.get_market_filters(cfg.symbol) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Market filters unavailable for exit clip: {exc}")
        clipped, clip_reason = clip_quantity(portfolio.btc, price, filters)
        if clip_reason:
            logger.warning(
                f"{exit_reason} tripped but position not sellable "
                f"({clip_reason}) — falling through to normal flow"
            )
        else:
            qty = float(clipped)
            logger.info(
                f"EXIT {exit_reason}: SELL {qty} @ ~{price} "
                f"(entry {entry_before})"
            )
            order = executor.place_order(
                cfg.symbol, "sell", qty, ref_price=price
            )
            fill = order.get("fill", {}) or {}
            exit_ts = datetime.now(timezone.utc).isoformat()
            exit_note = f"{exit_reason}: entry {entry_before}, price {price}"
            _append_decision(
                {
                    "timestamp": exit_ts,
                    "mode": cfg.trading_mode,
                    "symbol": cfg.symbol,
                    "side": "SELL",
                    "quantity": qty,
                    "price": price,
                    "filled_qty": fill.get("filled_qty", ""),
                    "avg_fill_price": fill.get("avg_fill_price", ""),
                    "fee": fill.get("fee", ""),
                    "fee_currency": fill.get("fee_currency", ""),
                    "llm_confidence": 1.0,
                    "llm_reasoning": "deterministic exit — LLM not consulted",
                    "filter_passed": True,
                    "filter_reasons": exit_note,
                    "order_id": str(order.get("id", "")),
                }
            )
            _notify_decision(on_decision, {
                "timestamp": exit_ts,
                "side": "SELL",
                "price": price,
                "quantity": qty,
                "llm_confidence": 1.0,
                "llm_reasoning": "deterministic exit — LLM not consulted",
                "filter_passed": True,
                "block_reasons": [exit_note],
                "order_id": str(order.get("id", "")),
                "fill": fill,
            })
            return

    # 2. Compute indicators
    df = compute_all(df, cfg)

    # 3. LLM advisory signal
    snapshot = build_market_snapshot(df, ticker, cfg)
    llm_result = llm.get_signal(snapshot)

    # 4. Deterministic rule filter
    filter_result = rule_filter.evaluate(df, llm_result["signal"])

    # 4b. Shadow-mode filter evaluation — all 5 variants logged for analysis.
    # Only the real filter_result above gates actual order placement.
    from strategy.shadow_filter import build_variants

    shadow_variants = build_variants(cfg)
    last = df.iloc[-1]
    shadow_price = float(last["close"])
    rsi_val = float(last.get("rsi", 50))
    macd_hist_val = float(last.get("macd_hist", 0))
    ema_fast_val = float(last.get(f"ema_{cfg.ema_fast}", shadow_price))
    shadow_rows: list[dict] = []

    for variant_name, filter_cfg in shadow_variants.items():
        sr = rule_filter.evaluate(df, llm_result["signal"], filter_cfg=filter_cfg)
        shadow_rows.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "variant": variant_name,
            "symbol": cfg.symbol,
            "llm_signal": llm_result["signal"],
            "allowed": sr.allowed,
            "reasons": "; ".join(sr.reasons),
            "price": shadow_price,
            "rsi": rsi_val,
            "macd_hist": macd_hist_val,
            "ema_fast_val": ema_fast_val,
        })

    _shadow_append_rows(shadow_rows)

    # 5. Risk checks
    trade_allowed = filter_result.allowed
    block_reasons = list(filter_result.reasons)

    if trade_allowed:
        open_pos = executor.get_open_positions()
        # Equity-based daily PnL from the ledger — enforces MAX_DAILY_LOSS_PCT.
        # Legacy no-portfolio path keeps 0.0 (limit unenforceable without a
        # ledger). getattr keeps portfolio-like test stubs valid.
        daily_pnl = 0.0
        pnl_fn = getattr(portfolio, "daily_pnl_pct", None) if portfolio is not None else None
        if callable(pnl_fn):
            daily_pnl = pnl_fn(price)
        risk_ok, risk_reason = risk.can_trade(
            daily_pnl_pct=daily_pnl,
            open_positions=open_pos,
            side=llm_result["signal"],
        )
        if not risk_ok:
            trade_allowed = False
            block_reasons.append(risk_reason)

    # 6. Place order (if allowed)
    order_id = ""
    quantity = 0.0
    fill: dict = {}
    side = llm_result["signal"]

    if trade_allowed and side in {"BUY", "SELL"}:
        try:
            if portfolio is not None:
                # Size off the ledger, clip to lot filters, gate on can_afford.
                quantity, skip_reason = _size_with_portfolio(
                    side, price, risk, portfolio, fetcher, cfg
                )
                if quantity <= 0:
                    trade_allowed = False
                    block_reasons.append(skip_reason)
                    logger.info(f"Skipping {side}: {skip_reason}")
                elif not portfolio.can_afford(side.lower(), quantity, price):
                    trade_allowed = False
                    msg = f"insufficient funds for {side} {quantity} @ {price}"
                    block_reasons.append(msg)
                    logger.info(f"Skipping tick: {msg}")
                else:
                    order = executor.place_order(
                        cfg.symbol, side.lower(), quantity, ref_price=price
                    )
                    order_id = str(order.get("id", ""))
                    fill = order.get("fill", {}) or {}
            else:
                # Legacy path (no ledger): size off the exchange/representative balance.
                if cfg.trading_mode == "dry-run":
                    free_usdt = 1_000.0
                else:
                    balance_data = fetcher.fetch_balance()
                    usdt_entry = balance_data.get("USDT") or {}
                    free_usdt = float(usdt_entry.get("free", 0.0))
                quantity = risk.calculate_position_size(free_usdt, price)
                if quantity > 0:
                    order = executor.place_order(cfg.symbol, side.lower(), quantity)
                    order_id = str(order.get("id", ""))
        except (NegativeBalanceError, PortfolioReconciliationError):
            # Ledger-integrity failure — never downgrade to a skipped tick.
            # Propagate to the loop's pause-and-alert handling.
            raise
        except Exception as exc:
            logger.error(f"Order placement error: {exc}")
            block_reasons.append(f"order error: {exc}")
    else:
        logger.info(
            f"No trade | signal={side} | "
            f"{'PASS' if filter_result.allowed else 'BLOCKED'} | "
            f"{'; '.join(block_reasons) or 'n/a'}"
        )

    # 7. Log every decision (with the real fill data when an order was placed)
    decision_ts = datetime.now(timezone.utc).isoformat()
    _append_decision(
        {
            "timestamp": decision_ts,
            "mode": cfg.trading_mode,
            "symbol": cfg.symbol,
            "side": side,
            "quantity": quantity,
            "price": price,
            "filled_qty": fill.get("filled_qty", ""),
            "avg_fill_price": fill.get("avg_fill_price", ""),
            "fee": fill.get("fee", ""),
            "fee_currency": fill.get("fee_currency", ""),
            "llm_confidence": llm_result["confidence"],
            "llm_reasoning": llm_result["reasoning"],
            "filter_passed": trade_allowed,
            "filter_reasons": "; ".join(block_reasons),
            "order_id": order_id,
        }
    )
    _notify_decision(on_decision, {
        "timestamp": decision_ts,
        "side": side,
        "price": price,
        "quantity": quantity,
        "llm_confidence": llm_result["confidence"],
        "llm_reasoning": llm_result["reasoning"],
        "filter_passed": trade_allowed,
        "block_reasons": list(block_reasons),
        "order_id": order_id,
        "fill": fill,
    })
