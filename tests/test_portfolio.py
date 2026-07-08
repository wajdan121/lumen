"""Tests for the Portfolio ledger and lot-size filters.

Covers the hard invariants: non-negative balances, idempotency by order_id,
Decimal exactness, atomic save/load round-trip, reconciliation drift halting,
fee handling, and a replay whose ending equity is hand-computed.
"""

from decimal import Decimal

import pytest

from core.portfolio import (
    NegativeBalanceError,
    Portfolio,
    PortfolioReconciliationError,
    clip_quantity,
)


def make(tmp_path, usdt="1000", btc="0"):
    return Portfolio(
        usdt=usdt,
        btc=btc,
        start_usdt=usdt,
        start_btc=btc,
        state_file=tmp_path / "portfolio.json",
    )


# ── apply_fill: buy / sell / fees ─────────────────────────────────────────

def test_apply_buy(tmp_path):
    p = make(tmp_path)
    applied = p.apply_fill("buy", "o1", "0.01", "50000", "0.5")
    assert applied is True
    # cost 500 + fee 0.5
    assert p.usdt == Decimal("499.5")
    assert p.btc == Decimal("0.01")


def test_apply_sell(tmp_path):
    p = make(tmp_path, usdt="0", btc="0.02")
    p.apply_fill("sell", "o1", "0.01", "60000", "0.6")
    # proceeds 600 - fee 0.6
    assert p.usdt == Decimal("599.4")
    assert p.btc == Decimal("0.01")


def test_fee_handling_reflected_in_equity(tmp_path):
    p = make(tmp_path)
    # cost 50, fee 2 → usdt 948, btc 0.001
    p.apply_fill("buy", "o1", "0.001", "50000", "2")
    assert p.usdt == Decimal("948")
    snap = p.snapshot("50000")
    # equity = 948 + 0.001*50000 = 998 → started at 1000, lost the 2 fee
    assert snap["equity"] == Decimal("998")


# ── Invariant 1: non-negative balances ────────────────────────────────────

def test_can_afford_buy_insufficient(tmp_path):
    p = make(tmp_path, usdt="100")
    assert p.can_afford("buy", "0.01", "50000") is False   # needs 500
    assert p.can_afford("buy", "0.001", "50000") is True    # needs 50


def test_can_afford_sell_insufficient(tmp_path):
    p = make(tmp_path, usdt="0", btc="0.005")
    assert p.can_afford("sell", "0.01", "50000") is False
    assert p.can_afford("sell", "0.004", "50000") is True


def test_apply_fill_rejects_negative_usdt(tmp_path):
    p = make(tmp_path, usdt="100")
    with pytest.raises(ValueError):
        p.apply_fill("buy", "o1", "0.01", "50000", "0")  # cost 500 > 100
    # state must be untouched and the order must NOT be marked applied
    assert p.usdt == Decimal("100")
    assert p.btc == Decimal("0")
    assert "o1" not in p._applied


def test_apply_fill_rejects_negative_btc(tmp_path):
    p = make(tmp_path, usdt="0", btc="0.001")
    with pytest.raises(ValueError):
        p.apply_fill("sell", "o1", "0.01", "50000", "0")  # selling more than held
    assert p.btc == Decimal("0.001")
    assert "o1" not in p._applied


def test_negative_balance_raises_precise_type(tmp_path):
    # The loop needs a precise type to distinguish an integrity halt from a
    # transient error. NegativeBalanceError subclasses ValueError.
    p = make(tmp_path, usdt="100")
    with pytest.raises(NegativeBalanceError):
        p.apply_fill("buy", "o1", "0.01", "50000", "0")


# ── Fee currency routing (Q3) ─────────────────────────────────────────────

def test_fee_in_quote_currency_reduces_usdt(tmp_path):
    p = make(tmp_path)
    # default fee_currency → USDT
    p.apply_fill("buy", "o1", "0.01", "50000", "0.5")
    assert p.usdt == Decimal("499.5")
    assert p.btc == Decimal("0.01")


def test_fee_in_base_currency_reduces_btc(tmp_path):
    p = make(tmp_path)
    # Market BUY with fee charged in BTC: you receive filled_qty minus the fee.
    p.apply_fill("buy", "o1", "0.01", "50000", "0.00001", fee_currency="BTC")
    assert p.usdt == Decimal("500")            # cost only, no USDT fee
    assert p.btc == Decimal("0.00999")         # 0.01 - 0.00001


def test_fee_in_untracked_asset_not_deducted(tmp_path):
    p = make(tmp_path)
    # Fee paid in BNB must NOT be silently taken from USDT.
    p.apply_fill("buy", "o1", "0.01", "50000", "0.1", fee_currency="BNB")
    assert p.usdt == Decimal("500")            # cost only; BNB fee untracked
    assert p.btc == Decimal("0.01")


def test_fees_list_single_currency(tmp_path):
    p = make(tmp_path)
    p.apply_fill("buy", "o1", "0.01", "50000", fees=[("0.5", "USDT")])
    assert p.usdt == Decimal("499.5")
    assert p.btc == Decimal("0.01")


def test_fees_list_multi_currency_routed_per_asset(tmp_path):
    p = make(tmp_path)
    # USDT fee → usdt; BTC fee → btc.
    p.apply_fill("buy", "o1", "0.01", "50000", fees=[("0.4", "USDT"), ("0.00001", "BTC")])
    assert p.usdt == Decimal("499.6")          # 1000 - 500 - 0.4
    assert p.btc == Decimal("0.00999")         # 0.01 - 0.00001


def test_fees_list_untracked_leg_not_deducted(tmp_path):
    p = make(tmp_path)
    p.apply_fill("buy", "o1", "0.01", "50000", fees=[("0.4", "USDT"), ("0.1", "BNB")])
    assert p.usdt == Decimal("499.6")          # only the USDT leg deducted
    assert p.btc == Decimal("0.01")            # BNB leg untracked, not taken from BTC


def test_fees_list_negative_balance_from_fee_halts(tmp_path):
    p = make(tmp_path, usdt="500")
    # cost 500 exactly, then a 0.5 USDT fee pushes it negative → halt.
    with pytest.raises(NegativeBalanceError):
        p.apply_fill("buy", "o1", "0.01", "50000", fees=[("0.5", "USDT")])
    assert p.usdt == Decimal("500")            # untouched
    assert "o1" not in p._applied


def test_untracked_fee_logs_audit_details(tmp_path):
    # reconcile() can't see a BNB fee, so the WARNING is the only audit trail —
    # it MUST carry order_id, amount, and currency.
    from loguru import logger

    captured: list[str] = []
    sink_id = logger.add(captured.append, level="WARNING")
    try:
        p = make(tmp_path)
        p.apply_fill("buy", "ord-xyz", "0.01", "50000", "0.123", fee_currency="BNB")
    finally:
        logger.remove(sink_id)

    blob = "".join(str(m) for m in captured)
    assert "ord-xyz" in blob   # order_id
    assert "0.123" in blob     # amount
    assert "BNB" in blob       # currency


# ── Invariant 2: idempotency by order_id ──────────────────────────────────

def test_idempotent_double_apply(tmp_path):
    p = make(tmp_path)
    assert p.apply_fill("buy", "dup", "0.01", "50000", "0") is True
    usdt_after, btc_after = p.usdt, p.btc
    # Re-applying the same order_id is a no-op.
    assert p.apply_fill("buy", "dup", "0.01", "50000", "0") is False
    assert p.usdt == usdt_after
    assert p.btc == btc_after


# ── save/load round-trip ──────────────────────────────────────────────────

def test_save_load_roundtrip_exact(tmp_path):
    p = make(tmp_path)
    p.apply_fill("buy", "o1", "0.01", "50000", "0.5")
    p.apply_fill("buy", "o2", "0.005", "60000", "0.3")

    p2 = Portfolio.load(tmp_path / "portfolio.json")
    assert p2.usdt == p.usdt
    assert p2.btc == p.btc
    assert p2.start_usdt == p.start_usdt
    assert p2.start_btc == p.start_btc
    assert p2._applied == p._applied


def test_load_or_init_creates_then_loads(tmp_path):
    sf = tmp_path / "portfolio.json"
    assert not sf.exists()

    p = Portfolio.load_or_init(state_file=sf, start_usdt="1234.56", start_btc="0.1")
    assert sf.exists()
    assert p.usdt == Decimal("1234.56")
    assert p.btc == Decimal("0.1")

    p.apply_fill("buy", "o1", "0.001", "50000", "0")
    # Second call must LOAD the existing file, not re-init from new start values.
    p2 = Portfolio.load_or_init(state_file=sf, start_usdt="999", start_btc="9")
    assert p2.usdt == p.usdt
    assert p2.btc == p.btc


# ── Invariant: Decimal exactness (no float drift) ─────────────────────────

def test_decimal_no_float_drift(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0")
    # 0.1 + 0.2 worth of fills that would drift under binary float.
    p.apply_fill("buy", "a", "0.1", "1", "0")   # cost 0.1
    p.apply_fill("buy", "b", "0.2", "1", "0")   # cost 0.2
    assert p.usdt == Decimal("999.7")           # exactly, not 999.6999999...
    assert p.btc == Decimal("0.3")


# ── reconcile: halt-and-alert on drift ────────────────────────────────────

def test_reconcile_within_tolerance_ok(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0")
    # 0.005 drift is under the 0.01 USDT tolerance — must not raise.
    p.reconcile("1000.005", "0", "50000")


def test_reconcile_flags_usdt_drift(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0")
    with pytest.raises(PortfolioReconciliationError):
        p.reconcile("900", "0", "50000")


def test_reconcile_flags_btc_drift(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0")
    with pytest.raises(PortfolioReconciliationError):
        p.reconcile("1000", "0.001", "50000")


# ── Replay: ending equity matches a hand-computed value ───────────────────

def test_replay_equity_matches_hand_computed(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0")
    synthetic_log = [
        # (side, order_id, filled_qty, fill_price, fee)
        ("buy", "f1", "0.01", "50000", "0.5"),   # usdt 1000-500-0.5 = 499.5 ; btc 0.01
        ("buy", "f2", "0.005", "60000", "0.3"),  # usdt 499.5-300-0.3 = 199.2 ; btc 0.015
        ("sell", "f3", "0.008", "70000", "0.4"), # usdt 199.2+560-0.4 = 758.8 ; btc 0.007
    ]
    for side, oid, qty, price, fee in synthetic_log:
        p.apply_fill(side, oid, qty, price, fee)

    assert p.usdt == Decimal("758.8")
    assert p.btc == Decimal("0.007")
    # equity @ 70000 = 758.8 + 0.007*70000 = 758.8 + 490 = 1248.8
    assert p.snapshot("70000")["equity"] == Decimal("1248.8")


# ── Invariant 4: lot-size / min-notional filters ──────────────────────────

def test_clip_below_min_lot():
    q, reason = clip_quantity("0.0005", "50000", {"amount_min": "0.001"})
    assert q == Decimal("0")
    assert reason and "min lot" in reason


def test_clip_step_floor():
    q, reason = clip_quantity(
        "0.0019", "50000", {"amount_step": "0.001", "amount_min": "0.001"}
    )
    assert q == Decimal("0.001")
    assert reason is None


def test_clip_below_min_notional():
    q, reason = clip_quantity("0.001", "5", {"cost_min": "10"})  # notional 0.005
    assert q == Decimal("0")
    assert reason and "notional" in reason


def test_clip_valid_passthrough():
    q, reason = clip_quantity(
        "0.01", "50000",
        {"amount_min": "0.001", "amount_step": "0.0001", "cost_min": "10"},
    )
    assert q == Decimal("0.01")
    assert reason is None


# ── Daily PnL (equity-based, persisted anchor) ────────────────────────────

def test_daily_pnl_first_call_anchors_and_returns_zero(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0.01")
    assert p.daily_pnl_pct("50000") == 0.0
    # anchor = 1000 + 0.01*50000 = 1500
    assert p.day_start_equity == Decimal("1500")
    assert p.day_start_date != ""


def test_daily_pnl_tracks_unrealized_equity_change(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0.01")
    p.daily_pnl_pct("50000")                     # anchor 1500
    # price drops → equity 1000 + 0.01*40000 = 1400 → (1400-1500)/1500
    assert p.daily_pnl_pct("40000") == pytest.approx(-100 / 1500)
    # price rises → equity 1600 → +100/1500
    assert p.daily_pnl_pct("60000") == pytest.approx(100 / 1500)


def test_daily_pnl_rolls_over_on_new_utc_day(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0")
    p.daily_pnl_pct("50000")
    # Simulate yesterday's stale anchor at a different equity.
    p.day_start_date = "2020-01-01"
    p.day_start_equity = Decimal("999999")
    assert p.daily_pnl_pct("50000") == 0.0       # re-anchored, not -99.9%
    assert p.day_start_equity == Decimal("1000")
    assert p.day_start_date != "2020-01-01"


def test_daily_pnl_anchor_persists_across_save_load(tmp_path):
    p = make(tmp_path, usdt="1000", btc="0.01")
    p.daily_pnl_pct("50000")                     # anchors + saves
    p2 = Portfolio.load(tmp_path / "portfolio.json")
    assert p2.day_start_equity == Decimal("1500")
    assert p2.day_start_date == p.day_start_date
    # Same-day reload continues measuring from the SAME anchor.
    assert p2.daily_pnl_pct("40000") == pytest.approx(-100 / 1500)


def test_daily_pnl_zero_guard_on_zero_anchor(tmp_path):
    p = make(tmp_path, usdt="0", btc="0")
    assert p.daily_pnl_pct("50000") == 0.0       # first call anchors at 0
    assert p.daily_pnl_pct("50000") == 0.0       # anchor 0 → guarded, no div/0


# ── Entry price lifecycle (drives SL/TP exits) ────────────────────────────

def test_entry_price_set_on_first_buy(tmp_path):
    p = make(tmp_path)
    assert p.entry_price is None
    p.apply_fill("buy", "e1", "0.01", "50000")
    assert p.entry_price == Decimal("50000")


def test_entry_price_weighted_average_when_adding(tmp_path):
    p = make(tmp_path, usdt="2000")
    p.apply_fill("buy", "e1", "0.01", "50000")   # cost 500
    p.apply_fill("buy", "e2", "0.01", "60000")   # cost 600
    # (0.01*50000 + 0.01*60000) / 0.02 = 55000
    assert p.entry_price == Decimal("55000")


def test_entry_price_unchanged_on_partial_sell(tmp_path):
    p = make(tmp_path)
    p.apply_fill("buy", "e1", "0.01", "50000")
    p.apply_fill("sell", "e2", "0.004", "55000")
    assert p.btc == Decimal("0.006")
    assert p.entry_price == Decimal("50000")     # realizing, not re-pricing


def test_entry_price_cleared_on_full_exit(tmp_path):
    p = make(tmp_path)
    p.apply_fill("buy", "e1", "0.01", "50000")
    p.apply_fill("sell", "e2", "0.01", "55000")
    assert p.btc == Decimal("0")
    assert p.entry_price is None


def test_entry_price_persists_across_save_load(tmp_path):
    p = make(tmp_path)
    p.apply_fill("buy", "e1", "0.01", "50000")
    p2 = Portfolio.load(tmp_path / "portfolio.json")
    assert p2.entry_price == Decimal("50000")
