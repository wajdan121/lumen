"""Executor ↔ Portfolio integration tests (offline, stubbed exchange/portfolio).

Covers the three step-4 closeouts:
  #1 partial fills — apply exactly once, at terminal state, with the CUMULATIVE
     amount; never on an intermediate partial poll; record ACTUAL not requested.
  #2 synthetic ids — prefixed and full-length so they can't collide.
  #3 ledger-integrity errors propagate through place_order, never downgraded.
"""

from decimal import Decimal

import pytest

from core.portfolio import NegativeBalanceError, PortfolioReconciliationError
from execution.trader import OrderExecutor


class _Cfg:
    def __init__(self, trading_mode, symbol="BTC/USDT"):
        self.trading_mode = trading_mode
        self.symbol = symbol


class _RecordingPortfolio:
    def __init__(self):
        self.calls = []

    def apply_fill(self, side, order_id, filled_qty, filled_price, fee=0, fee_currency=None, fees=None):
        self.calls.append(
            {
                "side": side,
                "order_id": order_id,
                "filled_qty": filled_qty,
                "filled_price": filled_price,
                "fee": fee,
                "fee_currency": fee_currency,
                "fees": fees,
            }
        )
        return True


class _RaisingPortfolio:
    def __init__(self, exc):
        self._exc = exc

    def apply_fill(self, *args, **kwargs):
        raise self._exc


class _FakeTestnetExchange:
    """Returns a terminal order that filled LESS than requested (partial-but-closed)."""

    def __init__(self, order):
        self._order = order

    def create_market_order(self, symbol, side, quantity):
        return dict(self._order)


class _Fetcher:
    def __init__(self, exchange=None):
        self._exchange = exchange

    def fetch_ticker(self, symbol):
        return {"last": 50000.0}


# ── #1 partial fills ──────────────────────────────────────────────────────

def test_records_actual_cumulative_fill_not_requested():
    # Requested 0.01 but the exchange only filled 0.008 (terminal/closed).
    order = {
        "id": "999111",
        "status": "closed",
        "filled": 0.008,
        "average": 50250.0,
        "amount": 0.01,
        "fee": {"cost": 0.4, "currency": "USDT"},
    }
    pf = _RecordingPortfolio()
    ex = OrderExecutor(_Cfg("testnet"), _Fetcher(_FakeTestnetExchange(order)), portfolio=pf)

    result = ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)

    assert len(pf.calls) == 1                                  # applied exactly once
    call = pf.calls[0]
    assert call["order_id"] == "999111"
    assert _d(call["filled_qty"]) == Decimal("0.008")          # ACTUAL, not 0.01
    assert _d(call["filled_price"]) == Decimal("50250.0")
    assert call["fees"] == [(Decimal("0.4"), "USDT")]
    assert result["fill"]["filled_qty"] == 0.008


def test_partial_then_terminal_applies_once_with_cumulative():
    # Simulate polling the SAME order_id twice: first non-terminal, then terminal.
    pf = _RecordingPortfolio()
    ex = OrderExecutor(_Cfg("testnet"), _Fetcher(), portfolio=pf)

    open_order = {
        "id": "ord1", "status": "open", "mode": "testnet",
        "filled": 0.004, "average": 50000.0, "amount": 0.01,
        "fee": {"cost": 0.2, "currency": "USDT"},
    }
    closed_order = {
        "id": "ord1", "status": "closed", "mode": "testnet",
        "filled": 0.01, "average": 50100.0, "amount": 0.01,
        "fee": {"cost": 0.5, "currency": "USDT"},
    }

    # First poll: partial/open → must NOT apply (avoids poisoning order_id).
    ex._maybe_apply_fill(open_order, "buy", 0.01, 50000.0)
    assert pf.calls == []

    # Terminal poll: applies once with the FINAL cumulative amount.
    ex._maybe_apply_fill(closed_order, "buy", 0.01, 50000.0)
    assert len(pf.calls) == 1
    assert _d(pf.calls[0]["filled_qty"]) == Decimal("0.01")
    assert _d(pf.calls[0]["filled_price"]) == Decimal("50100.0")


def test_fee_in_base_currency_routed_from_exchange_response():
    order = {
        "id": "abc", "status": "closed", "filled": 0.01, "average": 50000.0,
        "amount": 0.01, "fee": {"cost": 0.00001, "currency": "BTC"},
    }
    pf = _RecordingPortfolio()
    ex = OrderExecutor(_Cfg("testnet"), _Fetcher(_FakeTestnetExchange(order)), portfolio=pf)
    ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)
    assert pf.calls[0]["fees"] == [(Decimal("0.00001"), "BTC")]


# ── #1 canceled-with-partial-fill ─────────────────────────────────────────

def test_canceled_with_partial_fill_applies_cumulative():
    # status=canceled but filled>0 must still apply ONCE with the cumulative fill.
    order = {
        "id": "cxl1", "status": "canceled", "filled": 0.003, "average": 50000.0,
        "amount": 0.01, "fee": {"cost": 0.15, "currency": "USDT"},
    }
    pf = _RecordingPortfolio()
    ex = OrderExecutor(_Cfg("testnet"), _Fetcher(_FakeTestnetExchange(order)), portfolio=pf)
    ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)
    assert len(pf.calls) == 1
    assert _d(pf.calls[0]["filled_qty"]) == Decimal("0.003")    # cumulative, not "no fill"
    assert pf.calls[0]["fees"] == [(Decimal("0.15"), "USDT")]


def test_canceled_with_zero_fill_does_not_apply():
    order = {
        "id": "cxl0", "status": "canceled", "filled": 0.0, "average": 0.0,
        "amount": 0.01, "fee": {"cost": 0.0, "currency": "USDT"},
    }
    pf = _RecordingPortfolio()
    ex = OrderExecutor(_Cfg("testnet"), _Fetcher(_FakeTestnetExchange(order)), portfolio=pf)
    ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)
    assert pf.calls == []


# ── #2 missing average → decision-price ESTIMATE, logged ──────────────────

def test_missing_average_falls_back_to_ref_price_with_estimate_log():
    from loguru import logger

    order = {  # no usable average/price
        "id": "noavg", "status": "closed", "filled": 0.01, "average": None,
        "amount": 0.01, "fee": {"cost": 0.4, "currency": "USDT"},
    }
    pf = _RecordingPortfolio()
    ex = OrderExecutor(_Cfg("testnet"), _Fetcher(_FakeTestnetExchange(order)), portfolio=pf)

    captured: list[str] = []
    sink_id = logger.add(captured.append, level="WARNING")
    try:
        result = ex.place_order("BTC/USDT", "buy", 0.01, ref_price=49999.0)
    finally:
        logger.remove(sink_id)

    assert _d(pf.calls[0]["filled_price"]) == Decimal("49999.0")   # decision price
    assert _d(result["fill"]["avg_fill_price"]) == Decimal("49999.0")
    blob = "".join(str(m) for m in captured)
    assert "ESTIMATE" in blob and "noavg" in blob


# ── #3 multi-trade fee aggregation ────────────────────────────────────────

def test_fees_summed_across_trades_not_single_field():
    # Top-level fee reflects only ONE trade (0.2). The authoritative per-trade
    # fees sum to 0.5 — we must use the sum, not the single field.
    order = {
        "id": "multi", "status": "closed", "filled": 0.01, "average": 50000.0,
        "amount": 0.01,
        "fee": {"cost": 0.2, "currency": "USDT"},
        "trades": [
            {"fee": {"cost": 0.2, "currency": "USDT"}},
            {"fee": {"cost": 0.3, "currency": "USDT"}},
        ],
    }
    pf = _RecordingPortfolio()
    ex = OrderExecutor(_Cfg("testnet"), _Fetcher(_FakeTestnetExchange(order)), portfolio=pf)
    ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)
    assert pf.calls[0]["fees"] == [(Decimal("0.5"), "USDT")]       # summed, not 0.2


def test_fees_grouped_by_currency_across_trades():
    order = {
        "id": "mixed", "status": "closed", "filled": 0.01, "average": 50000.0,
        "amount": 0.01,
        "trades": [
            {"fee": {"cost": 0.4, "currency": "USDT"}},
            {"fee": {"cost": 0.001, "currency": "BNB"}},
        ],
    }
    pf = _RecordingPortfolio()
    ex = OrderExecutor(_Cfg("testnet"), _Fetcher(_FakeTestnetExchange(order)), portfolio=pf)
    result = ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)
    legs = dict((k, c) for c, k in pf.calls[0]["fees"])
    assert legs["USDT"] == Decimal("0.4")
    assert legs["BNB"] == Decimal("0.001")
    # CSV display summary flags multi-currency.
    assert result["fill"]["fee_currency"].startswith("MULTI:")


# ── #2 synthetic id collision-safety ──────────────────────────────────────

def test_synthetic_ids_are_prefixed_and_full_length():
    ex = OrderExecutor(_Cfg("dry-run"), _Fetcher())
    o1 = ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)
    o2 = ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)
    assert o1["id"].startswith("dry-")
    assert o1["id"] != o2["id"]
    # full uuid4 hex is 32 chars after the prefix
    assert len(o1["id"]) == len("dry-") + 32


# ── #3 ledger-integrity errors propagate (never downgraded) ───────────────

def test_negative_balance_error_propagates_through_place_order():
    ex = OrderExecutor(
        _Cfg("dry-run"), _Fetcher(),
        portfolio=_RaisingPortfolio(NegativeBalanceError("would go negative")),
    )
    with pytest.raises(NegativeBalanceError):
        ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)


def test_reconciliation_error_propagates_through_place_order():
    ex = OrderExecutor(
        _Cfg("dry-run"), _Fetcher(),
        portfolio=_RaisingPortfolio(PortfolioReconciliationError("drift")),
    )
    with pytest.raises(PortfolioReconciliationError):
        ex.place_order("BTC/USDT", "buy", 0.01, ref_price=50000.0)


# helper
def _d(x):
    return Decimal(str(x))
