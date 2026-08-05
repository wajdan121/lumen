"""Tests for shadow-mode filter variants."""

from unittest.mock import MagicMock

import pytest

from strategy.rule_filter import RuleFilter
from strategy.shadow_filter import FilterConfig, build_variants


@pytest.fixture
def mock_live_cfg():
    cfg = MagicMock()
    cfg.rsi_oversold = 30.0
    cfg.rsi_overbought = 70.0
    cfg.ema_fast = 9
    cfg.macd_buffer = 0.0
    cfg.ema_buffer_pct = 0.0
    cfg.ignore_trend_on_oversold = False
    return cfg


def test_all_variants_evaluate_without_error(mock_live_cfg):
    """All 5 variants evaluate against the same df without raising."""
    from tests.test_rule_filter import _make_df

    variants = build_variants(mock_live_cfg)
    rule_filter = RuleFilter(mock_live_cfg)
    df = _make_df(rsi=45, macd_hist=0.05, ema_9=95, close=100)

    for name, fcfg in variants.items():
        result = rule_filter.evaluate(df, "BUY", filter_cfg=fcfg)
        assert result is not None, f"variant {name} returned None"
        assert isinstance(result.allowed, bool), f"variant {name} allowed not bool"


def test_strict_equals_current_logic(mock_live_cfg):
    """'strict' variant produces same result as default (no filter_cfg)."""
    from tests.test_rule_filter import _make_df

    variants = build_variants(mock_live_cfg)
    rule_filter = RuleFilter(mock_live_cfg)

    scenarios = [
        ("BUY", 45, 0.05, 95, 100),    # ideal buy
        ("BUY", 75, 0.05, 95, 100),    # overbought
        ("BUY", 45, -0.01, 95, 100),   # negative macd
        ("BUY", 45, 0.05, 110, 100),   # price below ema
        ("SELL", 55, -0.05, 105, 100),  # ideal sell
        ("SELL", 25, -0.05, 105, 100),  # oversold
        ("SELL", 55, 0.01, 105, 100),   # positive macd
        ("SELL", 55, -0.05, 95, 100),   # price above ema
        ("HOLD", 50, 0.0, 100, 100),    # hold
    ]

    for signal, rsi, macd, ema9, close in scenarios:
        df = _make_df(rsi=rsi, macd_hist=macd, ema_9=ema9, close=close)
        default_result = rule_filter.evaluate(df, signal)
        strict_result = rule_filter.evaluate(df, signal, filter_cfg=variants["strict"])
        assert default_result.allowed == strict_result.allowed, (
            f"signal={signal} rsi={rsi} macd={macd} ema9={ema9} close={close}"
        )
        assert default_result.reasons == strict_result.reasons, (
            f"signal={signal} rsi={rsi} macd={macd} ema9={ema9} close={close}"
        )


def test_mean_reversion_skips_macd_ema(mock_live_cfg):
    """mean_reversion with BUY+oversold RSI skips MACD and EMA checks."""
    from tests.test_rule_filter import _make_df

    variants = build_variants(mock_live_cfg)
    rule_filter = RuleFilter(mock_live_cfg)

    # BUY signal, oversold RSI=25, negative MACD, price below EMA
    # strict: blocked (MACD negative + price below EMA)
    # mean_reversion: allowed (skips MACD/EMA on oversold BUY)
    df = _make_df(rsi=25, macd_hist=-0.05, ema_9=110, close=100)
    strict = rule_filter.evaluate(df, "BUY", filter_cfg=variants["strict"])
    mr = rule_filter.evaluate(df, "BUY", filter_cfg=variants["mean_reversion"])

    assert strict.allowed is False, "strict should block on bad MACD + EMA"
    assert mr.allowed is True, "mean_reversion should skip MACD/EMA on oversold BUY"


def test_loose_macd_allows_slightly_negative_histogram(mock_live_cfg):
    """loose_macd allows BUY with macd_hist=-30 (within 50 buffer)."""
    from tests.test_rule_filter import _make_df

    variants = build_variants(mock_live_cfg)
    rule_filter = RuleFilter(mock_live_cfg)

    df = _make_df(rsi=45, macd_hist=-30, ema_9=95, close=100)
    strict = rule_filter.evaluate(df, "BUY", filter_cfg=variants["strict"])
    loose = rule_filter.evaluate(df, "BUY", filter_cfg=variants["loose_macd"])

    assert strict.allowed is False, "strict: -30 <= 0 → blocked"
    assert loose.allowed is True, "loose_macd: -30 > -50 → allowed"


def test_loose_ema_allows_price_slightly_below_ema(mock_live_cfg):
    """loose_ema allows BUY when price is just under EMA (within 0.5% buffer)."""
    from tests.test_rule_filter import _make_df

    variants = build_variants(mock_live_cfg)
    rule_filter = RuleFilter(mock_live_cfg)

    # ema_9=100, close=99.6 → 0.4% below, within 0.5% buffer
    df = _make_df(rsi=45, macd_hist=0.05, ema_9=100, close=99.6)
    strict = rule_filter.evaluate(df, "BUY", filter_cfg=variants["strict"])
    loose = rule_filter.evaluate(df, "BUY", filter_cfg=variants["loose_ema"])

    assert strict.allowed is False, "strict: price 99.6 < EMA 100 → blocked"
    assert loose.allowed is True, "loose_ema: 99.6 > 100*(1-0.005)=99.5 → allowed"
