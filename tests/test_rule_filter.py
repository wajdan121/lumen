"""Unit tests for the deterministic rule filter."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from strategy.rule_filter import RuleFilter


@pytest.fixture
def config():
    cfg = MagicMock()
    cfg.rsi_oversold = 30.0
    cfg.rsi_overbought = 70.0
    cfg.ema_fast = 9
    cfg.ema_slow = 21
    cfg.macd_buffer = 0.0
    cfg.ema_buffer_pct = 0.0
    cfg.ignore_trend_on_oversold = False
    return cfg


@pytest.fixture
def filt(config):
    return RuleFilter(config)


def _make_df(
    rsi: float = 50.0,
    macd_hist: float = 0.01,
    ema_9: float = 99.0,
    close: float = 100.0,
    n_rows: int = 30,
) -> pd.DataFrame:
    """Build a minimal DataFrame with fixed indicator columns."""
    return pd.DataFrame(
        {
            "close": [close] * n_rows,
            "rsi": [rsi] * n_rows,
            "macd_hist": [macd_hist] * n_rows,
            "ema_9": [ema_9] * n_rows,
            "ema_21": [ema_9 - 10] * n_rows,
        }
    )


# ── HOLD ──────────────────────────────────────────────────────────────────

class TestHold:
    def test_hold_is_always_blocked(self, filt):
        result = filt.evaluate(_make_df(), "HOLD")
        assert result.allowed is False
        assert any("HOLD" in r for r in result.reasons)


# ── BUY ───────────────────────────────────────────────────────────────────

class TestBuy:
    def test_ideal_buy_passes(self, filt):
        # rsi=45, positive macd, price > ema9
        df = _make_df(rsi=45, macd_hist=0.05, ema_9=95, close=100)
        assert filt.evaluate(df, "BUY").allowed is True

    def test_overbought_rsi_blocks_buy(self, filt):
        df = _make_df(rsi=75, macd_hist=0.05, ema_9=95, close=100)
        result = filt.evaluate(df, "BUY")
        assert result.allowed is False
        assert any("RSI" in r for r in result.reasons)

    def test_rsi_at_overbought_threshold_blocks(self, filt):
        df = _make_df(rsi=70.0, macd_hist=0.05, ema_9=95, close=100)
        assert filt.evaluate(df, "BUY").allowed is False

    def test_negative_macd_blocks_buy(self, filt):
        df = _make_df(rsi=45, macd_hist=-0.01, ema_9=95, close=100)
        result = filt.evaluate(df, "BUY")
        assert result.allowed is False
        assert any("MACD" in r for r in result.reasons)

    def test_zero_macd_blocks_buy(self, filt):
        df = _make_df(rsi=45, macd_hist=0.0, ema_9=95, close=100)
        assert filt.evaluate(df, "BUY").allowed is False

    def test_price_below_ema_blocks_buy(self, filt):
        df = _make_df(rsi=45, macd_hist=0.05, ema_9=110, close=100)
        result = filt.evaluate(df, "BUY")
        assert result.allowed is False
        assert any("EMA" in r for r in result.reasons)

    def test_insufficient_rsi_data_blocks_buy(self, filt):
        df = _make_df(rsi=45, macd_hist=0.05, ema_9=95, close=100, n_rows=5)
        df["rsi"] = np.nan  # force all NaN
        assert filt.evaluate(df, "BUY").allowed is False

    def test_multiple_failures_reported(self, filt):
        # overbought RSI + negative MACD
        df = _make_df(rsi=80, macd_hist=-0.1, ema_9=95, close=100)
        result = filt.evaluate(df, "BUY")
        assert result.allowed is False
        assert len(result.reasons) >= 2


# ── SELL ──────────────────────────────────────────────────────────────────

class TestSell:
    def test_ideal_sell_passes(self, filt):
        # rsi=55, negative macd, price < ema9
        df = _make_df(rsi=55, macd_hist=-0.05, ema_9=105, close=100)
        assert filt.evaluate(df, "SELL").allowed is True

    def test_oversold_rsi_blocks_sell(self, filt):
        df = _make_df(rsi=25, macd_hist=-0.05, ema_9=105, close=100)
        result = filt.evaluate(df, "SELL")
        assert result.allowed is False

    def test_positive_macd_blocks_sell(self, filt):
        df = _make_df(rsi=55, macd_hist=0.01, ema_9=105, close=100)
        assert filt.evaluate(df, "SELL").allowed is False

    def test_price_above_ema_blocks_sell(self, filt):
        # price > ema_fast is wrong for a sell
        df = _make_df(rsi=55, macd_hist=-0.05, ema_9=95, close=100)
        assert filt.evaluate(df, "SELL").allowed is False
