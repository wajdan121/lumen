"""Shadow-mode filter variants for A/B testing filter thresholds.

Evaluated every tick alongside the live filter; results are logged to
shadow_trades.csv for offline analysis.  Only the "strict" variant drives
real orders.
"""

from dataclasses import dataclass


@dataclass
class FilterConfig:
    """Lightweight threshold config for RuleFilter.evaluate()."""
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    ema_fast: int = 9
    macd_buffer: float = 0.0
    ema_buffer_pct: float = 0.0
    ignore_trend_on_oversold: bool = False


def build_variants(live_cfg) -> dict[str, FilterConfig]:
    """Build the 5 named shadow variants from the live config's RSI/EMA values."""
    base = FilterConfig(
        rsi_overbought=live_cfg.rsi_overbought,
        rsi_oversold=live_cfg.rsi_oversold,
        ema_fast=live_cfg.ema_fast,
    )
    return {
        "strict": base,
        "loose_macd": FilterConfig(
            rsi_overbought=base.rsi_overbought,
            rsi_oversold=base.rsi_oversold,
            ema_fast=base.ema_fast,
            macd_buffer=50.0,
        ),
        "loose_ema": FilterConfig(
            rsi_overbought=base.rsi_overbought,
            rsi_oversold=base.rsi_oversold,
            ema_fast=base.ema_fast,
            ema_buffer_pct=0.005,
        ),
        "loose_both": FilterConfig(
            rsi_overbought=base.rsi_overbought,
            rsi_oversold=base.rsi_oversold,
            ema_fast=base.ema_fast,
            macd_buffer=50.0,
            ema_buffer_pct=0.005,
        ),
        "mean_reversion": FilterConfig(
            rsi_overbought=base.rsi_overbought,
            rsi_oversold=base.rsi_oversold,
            ema_fast=base.ema_fast,
            ignore_trend_on_oversold=True,
        ),
    }
