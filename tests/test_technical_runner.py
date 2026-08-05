"""Step-5 integration tests: CSV schema guard, ledger sizing, can_afford gating."""

import csv
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import strategy.technical_runner as tr
from config import load_config
from core.portfolio import Portfolio
from strategy.technical_runner import (
    CsvSchemaError,
    _size_with_portfolio,
    _validate_or_init_header,
    run_once,
)


# ── CSV schema guard (#3) ─────────────────────────────────────────────────

def test_header_init_on_absent_file(tmp_path):
    path = str(tmp_path / "trades.csv")
    _validate_or_init_header(path)
    with open(path, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert header == tr._CSV_FIELDS


def test_header_init_on_empty_file(tmp_path):
    path = tmp_path / "trades.csv"
    path.write_text("", encoding="utf-8")
    _validate_or_init_header(str(path))
    with open(path, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert header == tr._CSV_FIELDS


def test_header_current_schema_ok(tmp_path):
    path = tmp_path / "trades.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=tr._CSV_FIELDS).writeheader()
    _validate_or_init_header(str(path))  # must not raise


def test_header_legacy_schema_raises(tmp_path):
    path = tmp_path / "trades.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=tr._LEGACY_CSV_FIELDS).writeheader()
    with pytest.raises(CsvSchemaError) as exc:
        _validate_or_init_header(str(path))
    assert "LEGACY" in str(exc.value)


def test_header_unrecognized_raises(tmp_path):
    path = tmp_path / "trades.csv"
    path.write_text("foo,bar,baz\n1,2,3\n", encoding="utf-8")
    with pytest.raises(CsvSchemaError) as exc:
        _validate_or_init_header(str(path))
    assert "unrecognized" in str(exc.value).lower()


# ── Ledger sizing (#integration) ──────────────────────────────────────────

class _Cfg:
    symbol = "BTC/USDT"


class _Fetcher:
    def __init__(self, filters=None):
        self._filters = filters or {}

    def get_market_filters(self, symbol):
        return self._filters


def _risk():
    cfg = load_config()
    from risk.manager import RiskManager
    return RiskManager(cfg)


def test_size_buy_off_ledger_usdt(tmp_path):
    p = Portfolio(usdt="10000", btc="0", state_file=tmp_path / "p.json")
    qty, reason = _size_with_portfolio("BUY", 50000.0, _risk(), p, _Fetcher(), _Cfg())
    assert reason == ""
    # 10000 * 0.02 / 50000 = 0.004
    assert Decimal(str(qty)) == Decimal("0.004")


def test_size_sell_capped_at_held_btc(tmp_path):
    p = Portfolio(usdt="10000", btc="0.001", state_file=tmp_path / "p.json")
    # Notional sizing would give 0.004, but we hold only 0.001 → capped.
    qty, reason = _size_with_portfolio("SELL", 50000.0, _risk(), p, _Fetcher(), _Cfg())
    assert reason == ""
    assert Decimal(str(qty)) == Decimal("0.001")


def test_size_sell_no_position_skips(tmp_path):
    p = Portfolio(usdt="10000", btc="0", state_file=tmp_path / "p.json")
    qty, reason = _size_with_portfolio("SELL", 50000.0, _risk(), p, _Fetcher(), _Cfg())
    assert qty == 0.0
    assert "no BTC position" in reason


def test_size_below_min_notional_skips(tmp_path):
    p = Portfolio(usdt="10000", btc="0", state_file=tmp_path / "p.json")
    qty, reason = _size_with_portfolio(
        "BUY", 50000.0, _risk(), p, _Fetcher({"cost_min": "1000000000"}), _Cfg()
    )
    assert qty == 0.0
    assert "notional" in reason


# ── run_once integration: place vs skip ───────────────────────────────────

def _make_df():
    idx = pd.date_range("2024-01-01", periods=60, freq="h", tz="UTC")
    # Raw numpy arrays (no Series index) so columns align positionally, not by index.
    close = np.linspace(50000.0, 51000.0, 60)
    return pd.DataFrame(
        {
            "open": close, "high": close * 1.001,
            "low": close * 0.999, "close": close, "volume": np.ones(60),
        },
        index=idx,
    )


class _StubLLM:
    def __init__(self, signal):
        self._s = signal

    def get_signal(self, snapshot):
        return {"signal": self._s, "confidence": 0.9, "reasoning": "test"}


class _StubFilterResult:
    def __init__(self, allowed):
        self.allowed = allowed
        self.reasons = []


class _StubRuleFilter:
    def evaluate(self, df, signal, filter_cfg=None):
        return _StubFilterResult(True)


class _RunFetcher(_Fetcher):
    def __init__(self, df, filters=None):
        super().__init__(filters)
        self._df = df

    def fetch_ohlcv(self, symbol, timeframe, limit=100):
        return self._df.copy()

    def fetch_ticker(self, symbol):
        return {"last": float(self._df.iloc[-1]["close"]), "percentage": 0.0}


class _RecordingExecutor:
    def __init__(self):
        self.orders = []

    def get_open_positions(self):
        return 0

    def place_order(self, symbol, side, quantity, ref_price=None, **kw):
        self.orders.append((symbol, side, quantity, ref_price))
        return {
            "id": "t1",
            "fill": {
                "filled_qty": quantity,
                "avg_fill_price": ref_price,
                "fee": Decimal("0.1"),
                "fee_currency": "USDT",
            },
        }


def test_run_once_places_and_writes_fill_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()
    p = Portfolio(usdt="100000", btc="0", state_file=tmp_path / "p.json")

    run_once(cfg, fetcher, _StubLLM("BUY"), _StubRuleFilter(), _risk(), ex, portfolio=p)

    assert len(ex.orders) == 1                      # order placed off ledger sizing
    with open(tr.TRADE_LOG, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[-1]["order_id"] == "t1"
    assert rows[-1]["filled_qty"] != ""             # real fill columns populated
    assert rows[-1]["fee_currency"] == "USDT"


def test_run_once_skips_when_cannot_afford(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()

    class _BrokePortfolio:
        usdt = Decimal("100000")
        btc = Decimal("1")

        def can_afford(self, side, qty, price):
            return False

    run_once(cfg, fetcher, _StubLLM("BUY"), _StubRuleFilter(), _risk(), ex, portfolio=_BrokePortfolio())

    assert ex.orders == []                          # gated, no order placed
    with open(tr.TRADE_LOG, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert "insufficient funds" in rows[-1]["filter_reasons"]


def test_run_once_passes_ledger_daily_pnl_to_risk(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()

    # Anchor today's equity at 200000 while actual equity is 100000 → -50%.
    p = Portfolio(usdt="100000", btc="0", state_file=tmp_path / "p.json")
    p.day_start_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    p.day_start_equity = Decimal("200000")

    class _RecordingRisk:
        def __init__(self):
            self.daily_pnl_seen = None

        def calculate_position_size(self, free_balance, price):
            return 0.001

        def can_trade(self, daily_pnl_pct, open_positions, side):
            self.daily_pnl_seen = daily_pnl_pct
            return True, ""

    risk = _RecordingRisk()
    run_once(cfg, fetcher, _StubLLM("BUY"), _StubRuleFilter(), risk, ex, portfolio=p)

    # MAX_DAILY_LOSS_PCT is finally enforceable: the risk check received the
    # ledger-derived equity PnL, not the old hardcoded 0.0.
    assert risk.daily_pnl_seen == pytest.approx(-0.5)


# ── Deterministic SL/TP exits (preempt the LLM) ───────────────────────────
# _make_df()'s last close (= decision price) is 51000.

class _ExplodingLLM:
    """Fails the test if the LLM is consulted on a deterministic exit."""

    def get_signal(self, snapshot):
        raise AssertionError("LLM must not be consulted on a deterministic exit")


def _held_portfolio(tmp_path, entry, btc="0.01", usdt="1000"):
    return Portfolio(
        usdt=usdt, btc=btc, entry_price=entry, state_file=tmp_path / "p.json"
    )


def test_stop_loss_exit_fires_before_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()  # defaults: SL 5%, TP 10%
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()
    p = _held_portfolio(tmp_path, entry="60000")  # 51000 <= 60000*0.95 → SL

    run_once(cfg, fetcher, _ExplodingLLM(), _StubRuleFilter(), _risk(), ex, portfolio=p)

    assert len(ex.orders) == 1
    symbol, side, qty, ref_price = ex.orders[0]
    assert side == "sell"
    assert Decimal(str(qty)) == Decimal("0.01")   # full held position
    assert ref_price == pytest.approx(51000.0)
    with open(tr.TRADE_LOG, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[-1]["filter_reasons"].startswith("stop-loss:")
    assert rows[-1]["llm_reasoning"] == "deterministic exit — LLM not consulted"
    assert rows[-1]["filter_passed"] == "True"


def test_take_profit_exit_fires(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()
    p = _held_portfolio(tmp_path, entry="40000")  # 51000 >= 40000*1.10 → TP

    run_once(cfg, fetcher, _ExplodingLLM(), _StubRuleFilter(), _risk(), ex, portfolio=p)

    assert len(ex.orders) == 1
    with open(tr.TRADE_LOG, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[-1]["filter_reasons"].startswith("take-profit:")


def test_exits_disabled_never_fire(tmp_path, monkeypatch):
    monkeypatch.setenv("STOP_LOSS_PCT", "0")
    monkeypatch.setenv("TAKE_PROFIT_PCT", "0")
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()
    p = _held_portfolio(tmp_path, entry="60000")  # would trip SL if enabled

    # HOLD signal → normal flow, no order; proves the LLM WAS consulted.
    run_once(cfg, fetcher, _StubLLM("HOLD"), _StubRuleFilter(), _risk(), ex, portfolio=p)
    assert ex.orders == []


def test_no_entry_price_skips_exit_check(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()
    p = _held_portfolio(tmp_path, entry=None)     # pre-existing untracked position

    run_once(cfg, fetcher, _StubLLM("HOLD"), _StubRuleFilter(), _risk(), ex, portfolio=p)
    assert ex.orders == []                         # normal flow, no exit fired


def test_dust_position_falls_through_to_normal_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    # Position below the exchange's min lot → exit clipped to zero → fall through.
    fetcher = _RunFetcher(_make_df(), filters={"amount_min": "0.001"})
    ex = _RecordingExecutor()
    p = _held_portfolio(tmp_path, entry="60000", btc="0.0001")

    run_once(cfg, fetcher, _StubLLM("HOLD"), _StubRuleFilter(), _risk(), ex, portfolio=p)
    assert ex.orders == []                         # no exit SELL was placed


def test_exit_sell_settles_in_ledger_and_cannot_oversell(tmp_path, monkeypatch):
    """End-to-end: exit SELL → real OrderExecutor → real Portfolio.apply_fill.

    The sell quantity is derived from the ledger's own btc (floored by lot
    clip), so the position lands at EXACTLY zero — never negative. Any
    overdraw would raise NegativeBalanceError inside apply_fill (covered by
    test_apply_fill_rejects_negative_btc).
    """
    from execution.trader import OrderExecutor

    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()                            # dry-run
    fetcher = _RunFetcher(_make_df())              # price 51000
    p = _held_portfolio(tmp_path, entry="60000", btc="0.01", usdt="1000")
    ex = OrderExecutor(cfg, fetcher, portfolio=p)  # REAL executor, fills apply

    run_once(cfg, fetcher, _ExplodingLLM(), _StubRuleFilter(), _risk(), ex, portfolio=p)

    assert p.btc == Decimal("0")                   # exact, not negative
    assert p.usdt == Decimal("1510")               # 1000 + 0.01 * 51000
    assert p.entry_price is None                   # position closed → cleared
    assert "dry-" in Portfolio.load(tmp_path / "p.json")._applied.copy().pop()


# ── on_decision callback (feeds the dashboard) ────────────────────────────

def test_on_decision_invoked_with_expected_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()
    p = Portfolio(usdt="100000", btc="0", state_file=tmp_path / "p.json")

    decisions = []
    run_once(cfg, fetcher, _StubLLM("BUY"), _StubRuleFilter(), _risk(), ex,
             portfolio=p, on_decision=decisions.append)

    assert len(decisions) == 1
    d = decisions[0]
    for key in ("timestamp", "side", "price", "quantity", "llm_confidence",
                "llm_reasoning", "filter_passed", "block_reasons",
                "order_id", "fill"):
        assert key in d, f"missing {key}"
    assert d["side"] == "BUY"
    assert d["order_id"] == "t1"


def test_on_decision_raising_callback_never_fails_tick(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()
    p = Portfolio(usdt="100000", btc="0", state_file=tmp_path / "p.json")

    def _boom(decision):
        raise RuntimeError("dashboard down")

    # Must not raise — observability never fails the tick.
    run_once(cfg, fetcher, _StubLLM("BUY"), _StubRuleFilter(), _risk(), ex,
             portfolio=p, on_decision=_boom)
    assert len(ex.orders) == 1                     # trade still happened


def test_on_decision_fires_on_exit_path(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "TRADE_LOG", str(tmp_path / "trades.csv"))
    cfg = load_config()
    fetcher = _RunFetcher(_make_df())
    ex = _RecordingExecutor()
    p = _held_portfolio(tmp_path, entry="60000")   # stop-loss trips

    decisions = []
    run_once(cfg, fetcher, _ExplodingLLM(), _StubRuleFilter(), _risk(), ex,
             portfolio=p, on_decision=decisions.append)

    assert len(decisions) == 1
    assert decisions[0]["side"] == "SELL"
    assert decisions[0]["block_reasons"][0].startswith("stop-loss:")
