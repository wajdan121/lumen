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
    def evaluate(self, df, signal):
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

