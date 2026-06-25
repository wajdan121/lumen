"""Unit tests for technical indicators.

All tests use deterministic price series — no external data needed.
"""

import numpy as np
import pandas as pd
import pytest

from indicators.technical import add_ema, add_macd, add_rsi, add_sma


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """30-row OHLCV DataFrame with a gentle uptrend."""
    close = [
        100, 102, 101, 103, 105, 104, 106, 107, 106, 108,
        109, 107, 108, 110, 112, 111, 113, 114, 113, 115,
        116, 118, 117, 119, 120, 118, 117, 116, 118, 119,
    ]
    return pd.DataFrame(
        {
            "open": close,
            "high": [c + 1 for c in close],
            "low": [c - 1 for c in close],
            "close": close,
            "volume": [1_000.0] * len(close),
        }
    )


class TestRSI:
    def test_column_added(self, sample_df):
        result = add_rsi(sample_df)
        assert "rsi" in result.columns

    def test_rsi_range_0_to_100(self, sample_df):
        result = add_rsi(sample_df)
        valid = result["rsi"].dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_initial_values_nan_before_warmup(self, sample_df):
        result = add_rsi(sample_df, period=14)
        # First value should be NaN
        assert np.isnan(result["rsi"].iloc[0])

    def test_values_appear_after_warmup(self, sample_df):
        result = add_rsi(sample_df, period=14)
        assert result["rsi"].dropna().shape[0] > 0

    def test_original_df_not_mutated(self, sample_df):
        original = sample_df["close"].copy()
        add_rsi(sample_df)
        pd.testing.assert_series_equal(sample_df["close"], original)

    def test_uptrend_gives_high_rsi(self, sample_df):
        # Strongly rising prices should produce RSI > 50
        rising = pd.DataFrame(
            {"close": list(range(50, 80)), "open": 0, "high": 0, "low": 0, "volume": 0}
        )
        result = add_rsi(rising, period=10)
        valid = result["rsi"].dropna()
        assert float(valid.iloc[-1]) > 50


class TestMACD:
    def test_columns_added(self, sample_df):
        result = add_macd(sample_df)
        for col in ("macd_line", "macd_signal", "macd_hist"):
            assert col in result.columns

    def test_histogram_equals_line_minus_signal(self, sample_df):
        result = add_macd(sample_df)
        expected = result["macd_line"] - result["macd_signal"]
        pd.testing.assert_series_equal(
            result["macd_hist"], expected, check_names=False, rtol=1e-9
        )

    def test_values_present_after_warmup(self, sample_df):
        result = add_macd(sample_df, fast=3, slow=6, signal=2)
        assert result["macd_line"].dropna().shape[0] > 0


class TestEMA:
    def test_column_named_correctly(self, sample_df):
        result = add_ema(sample_df, period=9)
        assert "ema_9" in result.columns

    def test_ema_is_smoother_than_raw(self):
        # EMA reduces noise on a stationary (mean-reverting) series.
        # Using a deterministic noisy flat series avoids the trending-series
        # problem where EMA lag can inflate std vs. raw prices.
        rng = np.random.default_rng(42)
        close = 100.0 + rng.normal(0, 5, 100)
        df = pd.DataFrame({"close": close, "open": 0, "high": 0, "low": 0, "volume": 0})
        result = add_ema(df, period=10)
        assert result["ema_10"].std() <= pd.Series(close).std()

    def test_ema_converges_to_constant(self):
        """EMA of a flat series must equal the constant."""
        df = pd.DataFrame({"close": [42.0] * 30, "open": 0, "high": 0, "low": 0, "volume": 0})
        result = add_ema(df, period=5)
        assert abs(float(result["ema_5"].iloc[-1]) - 42.0) < 1e-6


class TestSMA:
    def test_column_named_correctly(self, sample_df):
        result = add_sma(sample_df, period=5)
        assert "sma_5" in result.columns

    def test_sma_arithmetic_correctness(self, sample_df):
        result = add_sma(sample_df, period=5)
        expected = float(sum(sample_df["close"].iloc[0:5])) / 5
        assert abs(float(result["sma_5"].iloc[4]) - expected) < 1e-9

    def test_sma_initial_nan(self, sample_df):
        result = add_sma(sample_df, period=10)
        assert np.isnan(result["sma_10"].iloc[0])
