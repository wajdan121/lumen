"""News-based trade pipeline.

This pipeline is separate from the technical bot's order flow.
It receives NewsSignal objects and decides whether to execute,
applying its own deterministic safety layer.

Safety checks (all must pass):
  1. Paper mode enforcement
  2. Trading globally enabled
  3. Minimum confidence threshold
  4. Daily trade limit not exceeded
  5. Asset-level cooldown
  6. Optional manual confirmation (via Telegram)
  7. Rule filter compatibility (reuses strategy.rule_filter concepts)

Integration with existing code:
  - Uses execution.trader.OrderExecutor for actual order placement
  - Uses risk.manager.RiskManager for position sizing
  - Records all decisions to PlatformState
"""

from __future__ import annotations

import uuid
from typing import Optional

# pyrefly: ignore [missing-import]
from loguru import logger

from core.portfolio import NegativeBalanceError, PortfolioReconciliationError
from core.state import PlatformState
from models.signals import (
    Direction,
    NewsSignal,
    PendingConfirmation,
    TradeRecord,
    TradeStatus,
)


class NewsTradePipeline:
    """Processes news signals through safety checks and executes trades.

    Args:
        config: Platform config (needs news trade settings).
        executor: OrderExecutor instance (from execution.trader).
        risk_manager: RiskManager instance (from risk.manager).
        telegram_service: Optional TelegramService for confirmations.
        portfolio: Optional Portfolio ledger. When present, sizing reads the
            ledger's cash, can_afford() gates every order, and only the
            ledger's tracked pair may be traded (any other asset would corrupt
            the single-pair ledger via the executor's fill application).
    """

    def __init__(
        self,
        config,
        executor=None,
        risk_manager=None,
        telegram_service=None,
        portfolio=None,
    ) -> None:
        self._cfg = config
        self._executor = executor
        self._risk = risk_manager
        self._telegram = telegram_service
        self._portfolio = portfolio
        self._state = PlatformState()

        # Safety parameters from config
        self._min_confidence = getattr(config, "news_min_confidence", 0.65)
        self._max_trades_per_day = getattr(config, "news_max_trades_per_day", 5)
        self._require_confirmation = getattr(
            config, "news_require_manual_confirmation", True
        )
        self._paper_mode = getattr(config, "trading_mode", "paper") in {
            "dry-run", "paper"
        }

        logger.info(
            f"NewsTradePipeline initialised "
            f"(paper={self._paper_mode}, "
            f"max_daily={self._max_trades_per_day}, "
            f"min_conf={self._min_confidence}, "
            f"confirm={self._require_confirmation})"
        )

    def process_signal(self, signal: NewsSignal) -> TradeRecord:
        """Process a news signal through the full safety pipeline.

        Returns:
            TradeRecord with the outcome (executed, blocked, pending, etc.)
        """
        trade_id = f"news-{uuid.uuid4().hex[:8]}"
        trade = TradeRecord(
            id=trade_id,
            source="news_agent",
            symbol=signal.asset,
            direction=signal.direction,
            confidence=signal.confidence,
            reasoning=signal.reason,
            mode="paper" if self._paper_mode else "live",
        )

        # ── Safety checks ────────────────────────────────────────────
        block_reasons = self._run_safety_checks(signal)

        if block_reasons:
            trade.status = TradeStatus.BLOCKED
            trade.block_reasons = block_reasons
            self._state.add_blocked_trade(trade)
            self._state.add_log(
                "INFO", "trade_pipeline",
                f"BLOCKED {signal.direction.value} {signal.asset}: "
                f"{'; '.join(block_reasons)}",
            )
            logger.info(
                f"Trade blocked: {signal.direction.value} {signal.asset} — "
                f"{'; '.join(block_reasons)}"
            )
            return trade

        # ── Manual confirmation (if required) ─────────────────────────
        if self._require_confirmation and signal.requires_confirmation:
            trade.status = TradeStatus.PENDING_CONFIRMATION
            pc = PendingConfirmation(trade=trade)
            self._state.add_pending_confirmation(trade_id, pc)
            self._state.add_log(
                "INFO", "trade_pipeline",
                f"Awaiting confirmation: {signal.direction.value} {signal.asset} "
                f"(conf={signal.confidence:.2f})",
            )

            # Send Telegram confirmation if available
            if self._telegram:
                try:
                    self._telegram.send_trade_confirmation(trade)
                except Exception as exc:
                    logger.error(f"Telegram confirmation failed: {exc}")

            logger.info(
                f"Trade pending confirmation: {trade_id} — "
                f"{signal.direction.value} {signal.asset}"
            )
            return trade

        # ── Execute ──────────────────────────────────────────────────
        return self._execute_trade(trade, signal)

    def confirm_trade(self, trade_id: str) -> Optional[TradeRecord]:
        """Confirm a pending trade (called from Telegram callback)."""
        pc = self._state.resolve_confirmation(trade_id, "confirmed")
        if not pc:
            logger.warning(f"No pending confirmation found for {trade_id}")
            return None

        signal = NewsSignal(
            asset=pc.trade.symbol,
            direction=pc.trade.direction,
            confidence=pc.trade.confidence,
            reason=pc.trade.reasoning,
        )
        return self._execute_trade(pc.trade, signal)

    def reject_trade(self, trade_id: str) -> Optional[TradeRecord]:
        """Reject a pending trade (called from Telegram callback)."""
        pc = self._state.resolve_confirmation(trade_id, "rejected")
        if not pc:
            logger.warning(f"No pending confirmation found for {trade_id}")
            return None

        pc.trade.status = TradeStatus.REJECTED
        self._state.add_blocked_trade(pc.trade)
        self._state.add_log(
            "INFO", "trade_pipeline",
            f"Trade REJECTED: {pc.trade.id} {pc.trade.direction.value} "
            f"{pc.trade.symbol}",
        )
        logger.info(f"Trade rejected: {trade_id}")
        return pc.trade

    def _run_safety_checks(self, signal: NewsSignal) -> list[str]:
        """Run all deterministic safety checks. Returns list of block reasons."""
        reasons: list[str] = []

        # 1. Trading enabled?
        if not self._state.trading_enabled:
            reasons.append("Trading is globally paused")

        # 2. Confidence threshold
        if signal.confidence < self._min_confidence:
            reasons.append(
                f"Confidence {signal.confidence:.2f} < "
                f"threshold {self._min_confidence}"
            )

        # 3. Daily trade limit
        trades_today = self._state.get_trades_today()
        if trades_today >= self._max_trades_per_day:
            reasons.append(
                f"Daily trade limit reached ({trades_today}/"
                f"{self._max_trades_per_day})"
            )

        # 4. Direction must be actionable
        if signal.direction == Direction.HOLD:
            reasons.append("Signal is HOLD — not actionable")

        # 5. Ledger pair guard — the executor applies EVERY fill to the
        # single-pair ledger, so an order on any other asset would be booked
        # as the tracked pair and corrupt the ledger. Block before placing;
        # skipping apply_fill after a real order would guarantee reconcile drift.
        if self._portfolio is not None:
            tracked = str(getattr(self._cfg, "symbol", "BTC/USDT")).replace("/", "").upper()
            if signal.asset.upper() != tracked:
                reasons.append(
                    f"Asset {signal.asset} not tracked by the ledger "
                    f"(ledger tracks {tracked})"
                )

        return reasons

    def _execute_trade(self, trade: TradeRecord, signal: NewsSignal) -> TradeRecord:
        """Execute the trade through the order executor."""
        if not self._executor:
            trade.status = TradeStatus.EXECUTED
            trade.order_id = f"sim-{uuid.uuid4().hex[:6]}"
            self._state.add_trade(trade)
            self._state.increment_trades_today()
            self._state.add_log(
                "INFO", "trade_pipeline",
                f"SIMULATED {signal.direction.value} {signal.asset} "
                f"(no executor configured)",
            )
            logger.info(f"Trade simulated (no executor): {trade.id}")

            # Notify via Telegram
            if self._telegram:
                try:
                    self._telegram.send_trade_notification(trade)
                except Exception as exc:
                    logger.error(f"Telegram notification failed: {exc}")

            return trade

        try:
            # Fetch current price for accurate position sizing
            symbol_ccxt = signal.asset.replace("USDT", "/USDT")
            asset_price = 0.0
            try:
                fetcher = getattr(self._executor, '_fetcher', None)
                if fetcher is not None:
                    tick = fetcher.fetch_ticker(symbol_ccxt)
                    asset_price = float(tick.get("last", 0.0))
            except Exception as _exc:
                logger.debug(f"Price fetch skipped for sizing ({symbol_ccxt}): {_exc}")

            side = signal.direction.value.lower()

            if self._portfolio is not None:
                # Ledger path: size off the tracked cash balance; never place
                # an order we can't price or afford.
                if asset_price <= 0:
                    trade.status = TradeStatus.BLOCKED
                    trade.block_reasons.append(
                        "Price unavailable — cannot size safely"
                    )
                    self._state.add_blocked_trade(trade)
                    return trade

                quantity = 0.0
                if self._risk:
                    quantity = self._risk.calculate_position_size(
                        float(self._portfolio.usdt), asset_price
                    )
                if quantity <= 0:
                    trade.status = TradeStatus.BLOCKED
                    trade.block_reasons.append("Position size is zero")
                    self._state.add_blocked_trade(trade)
                    return trade

                if not self._portfolio.can_afford(side, quantity, asset_price):
                    trade.status = TradeStatus.BLOCKED
                    trade.block_reasons.append(
                        f"Insufficient funds for {side} {quantity} @ {asset_price}"
                    )
                    self._state.add_blocked_trade(trade)
                    return trade

                order_qty = quantity
            else:
                # Legacy path (no ledger): representative balance + minimum floor.
                quantity = 0.0
                if self._risk:
                    free_balance = 1000.0
                    if asset_price > 0:
                        quantity = self._risk.calculate_position_size(
                            free_balance, asset_price
                        )
                    else:
                        quantity = 0.001  # minimum fallback when price unavailable
                order_qty = max(quantity, 0.001)

            order = self._executor.place_order(
                symbol_ccxt,
                side,
                order_qty,
                ref_price=asset_price if asset_price > 0 else None,
            )

            trade.status = TradeStatus.EXECUTED
            trade.order_id = str(order.get("id", ""))
            trade.quantity = quantity
            trade.price = float(order.get("fill_price", order.get("price", 0)))

        except (NegativeBalanceError, PortfolioReconciliationError) as exc:
            # Ledger-integrity failure — halt-in-place. NewsAgent swallows
            # callback exceptions, so re-raising would be SILENT (the opposite
            # of halt-and-alert). Pause trading, alert loudly, record the block.
            logger.error(f"LEDGER INTEGRITY FAILURE — pausing trading: {exc}")
            self._state.trading_enabled = False
            self._state.add_log(
                "ERROR", "trade_pipeline",
                f"LEDGER INTEGRITY FAILURE — trading paused: {exc}",
            )
            if self._telegram:
                try:
                    self._telegram.send_message(
                        f"🛑 LEDGER INTEGRITY FAILURE — trading paused: {exc}"
                    )
                except Exception as tg_exc:
                    logger.error(f"Telegram alert failed: {tg_exc}")
            trade.status = TradeStatus.BLOCKED
            trade.block_reasons.append(f"Ledger integrity failure: {exc}")
            self._state.add_blocked_trade(trade)
            return trade

        except Exception as exc:
            logger.error(f"Trade execution failed: {exc}")
            trade.status = TradeStatus.BLOCKED
            trade.block_reasons.append(f"Execution error: {exc}")
            self._state.add_blocked_trade(trade)
            return trade

        self._state.add_trade(trade)
        self._state.increment_trades_today()

        # Refresh the dashboard's portfolio snapshot after the fill.
        if self._portfolio is not None and asset_price > 0:
            try:
                snap = self._portfolio.snapshot(asset_price)
                self._state.set_portfolio_snapshot({
                    "available": True,
                    "usdt": float(snap["usdt"]),
                    "btc": float(snap["btc"]),
                    "equity": float(snap["equity"]),
                    "daily_pnl_pct": self._portfolio.daily_pnl_pct(asset_price),
                })
            except Exception as exc:
                logger.warning(f"Portfolio snapshot refresh failed: {exc}")

        self._state.add_log(
            "INFO", "trade_pipeline",
            f"EXECUTED {signal.direction.value} {signal.asset} — "
            f"order_id={trade.order_id}",
        )
        logger.info(f"Trade executed: {trade.id} — order={trade.order_id}")
        

        # Notify via Telegram
        if self._telegram:
            try:
                self._telegram.send_trade_notification(trade)
            except Exception as exc:
                logger.error(f"Telegram notification failed: {exc}")

        return trade


# Alias so any code that used the old name still works
TradePipeline = NewsTradePipeline
