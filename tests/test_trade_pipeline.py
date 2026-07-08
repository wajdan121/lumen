"""Tests for the news trade pipeline's money path (Phase 1: ledger wiring).

Covers: safety checks, ledger-based sizing, can_afford gating, the
non-tracked-asset guard, price-unavailable blocking, and halt-in-place on
ledger-integrity errors (pause + alert, never re-raise — NewsAgent swallows
callback exceptions, so raising would be silent).
"""

from decimal import Decimal

import pytest

from core.portfolio import NegativeBalanceError, Portfolio
from core.state import PlatformState
from models.signals import Direction, NewsSignal, TradeStatus
from services.trade_pipeline import NewsTradePipeline


@pytest.fixture(autouse=True)
def reset_platform_state():
    """PlatformState is a singleton — reset per test for hermetic state."""
    PlatformState._instance = None
    yield
    PlatformState._instance = None


class _Cfg:
    symbol = "BTC/USDT"
    trading_mode = "dry-run"
    news_min_confidence = 0.65
    news_max_trades_per_day = 5
    news_require_manual_confirmation = False
    risk_pct = 0.02
    max_daily_loss_pct = 0.05
    max_positions = 1


class _Risk:
    """Real sizing math without importing config-heavy RiskManager setup."""

    def calculate_position_size(self, free_balance, price):
        if price <= 0 or free_balance <= 0:
            return 0.0
        return (free_balance * 0.02) / price


class _Fetcher:
    def __init__(self, price=50000.0):
        self.price = price

    def fetch_ticker(self, symbol):
        return {"last": self.price}


class _Executor:
    def __init__(self, fetcher=None, raise_exc=None):
        self._fetcher = fetcher or _Fetcher()
        self._raise = raise_exc
        self.orders = []

    def place_order(self, symbol, side, quantity, ref_price=None, **kw):
        if self._raise is not None:
            raise self._raise
        self.orders.append(
            {"symbol": symbol, "side": side, "quantity": quantity, "ref_price": ref_price}
        )
        return {"id": "news-ord-1", "fill_price": self._fetcher.price}


class _Telegram:
    def __init__(self):
        self.messages = []

    def send_message(self, text):
        self.messages.append(text)

    def send_trade_notification(self, trade):
        pass

    def send_trade_confirmation(self, trade):
        pass


def _signal(asset="BTCUSDT", direction=Direction.BUY, confidence=0.9):
    return NewsSignal(
        asset=asset,
        direction=direction,
        confidence=confidence,
        reason="test signal",
        requires_confirmation=False,
    )


def _portfolio(tmp_path, usdt="10000", btc="0"):
    return Portfolio(
        usdt=usdt, btc=btc, state_file=tmp_path / "p.json",
        base_ccy="BTC", quote_ccy="USDT",
    )


def _pipeline(tmp_path, *, portfolio=None, executor=None, telegram=None):
    return NewsTradePipeline(
        config=_Cfg(),
        executor=executor if executor is not None else _Executor(),
        risk_manager=_Risk(),
        telegram_service=telegram,
        portfolio=portfolio if portfolio is not None else _portfolio(tmp_path),
    )


# ── Safety checks ─────────────────────────────────────────────────────────

def test_blocked_when_trading_paused(tmp_path):
    p = _pipeline(tmp_path)
    PlatformState().trading_enabled = False
    trade = p.process_signal(_signal())
    assert trade.status == TradeStatus.BLOCKED
    assert any("paused" in r for r in trade.block_reasons)


def test_blocked_low_confidence(tmp_path):
    p = _pipeline(tmp_path)
    trade = p.process_signal(_signal(confidence=0.3))
    assert trade.status == TradeStatus.BLOCKED
    assert any("Confidence" in r for r in trade.block_reasons)


def test_blocked_daily_limit(tmp_path):
    p = _pipeline(tmp_path)
    state = PlatformState()
    for _ in range(5):
        state.increment_trades_today()
    trade = p.process_signal(_signal())
    assert trade.status == TradeStatus.BLOCKED
    assert any("Daily trade limit" in r for r in trade.block_reasons)


def test_hold_not_actionable(tmp_path):
    p = _pipeline(tmp_path)
    trade = p.process_signal(_signal(direction=Direction.HOLD))
    assert trade.status == TradeStatus.BLOCKED


def test_non_tracked_asset_blocked_before_order(tmp_path):
    ex = _Executor()
    p = _pipeline(tmp_path, executor=ex)
    trade = p.process_signal(_signal(asset="ETHUSDT"))
    assert trade.status == TradeStatus.BLOCKED
    assert any("not tracked by the ledger" in r for r in trade.block_reasons)
    assert ex.orders == []  # blocked BEFORE placing — no ledger corruption


# ── Ledger sizing + gating ────────────────────────────────────────────────

def test_ledger_sizing_and_ref_price_forwarded(tmp_path):
    ex = _Executor(fetcher=_Fetcher(price=50000.0))
    p = _pipeline(tmp_path, executor=ex, portfolio=_portfolio(tmp_path, usdt="10000"))
    trade = p.process_signal(_signal())
    assert trade.status == TradeStatus.EXECUTED
    assert len(ex.orders) == 1
    order = ex.orders[0]
    # 10000 * 2% / 50000 = 0.004 — sized off the LEDGER, not hardcoded 1000
    assert Decimal(str(order["quantity"])) == Decimal("0.004")
    assert order["ref_price"] == 50000.0
    assert order["symbol"] == "BTC/USDT"


def test_price_unavailable_blocks(tmp_path):
    ex = _Executor(fetcher=_Fetcher(price=0.0))
    p = _pipeline(tmp_path, executor=ex)
    trade = p.process_signal(_signal())
    assert trade.status == TradeStatus.BLOCKED
    assert any("Price unavailable" in r for r in trade.block_reasons)
    assert ex.orders == []


def test_insufficient_funds_blocks(tmp_path):
    # SELL with zero BTC held → can_afford False → blocked, no order.
    ex = _Executor()
    p = _pipeline(
        tmp_path, executor=ex, portfolio=_portfolio(tmp_path, usdt="10000", btc="0")
    )
    trade = p.process_signal(_signal(direction=Direction.SELL))
    assert trade.status == TradeStatus.BLOCKED
    assert any("Insufficient funds" in r for r in trade.block_reasons)
    assert ex.orders == []


# ── Halt-in-place on ledger integrity errors ──────────────────────────────

def test_negative_balance_halts_in_place_never_raises(tmp_path):
    tg = _Telegram()
    ex = _Executor(raise_exc=NegativeBalanceError("fill would overdraw"))
    p = _pipeline(tmp_path, executor=ex, telegram=tg)

    trade = p.process_signal(_signal())  # must NOT raise

    assert trade.status == TradeStatus.BLOCKED
    assert any("Ledger integrity failure" in r for r in trade.block_reasons)
    assert PlatformState().trading_enabled is False          # trading paused
    assert any("LEDGER INTEGRITY" in m for m in tg.messages)  # alert sent
