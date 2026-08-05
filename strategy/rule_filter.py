"""Deterministic rule-based trade gate.

ALL rules must pass for a trade to be allowed. The LLM suggestion is one
input to this filter, not a bypass of it. If the LLM says BUY but any
deterministic rule disagrees, the trade is blocked.

Rules checked:
  1. LLM signal must not be HOLD.
  2. RSI must not be in extreme territory for the requested direction.
  3. (mean-reversion skip — conditionally bypasses MACD + EMA)
  4. MACD histogram direction must agree with the signal.
  5. Price must be on the correct side of the fast EMA.
  6. Enough candles must exist for reliable indicator values.
"""

from dataclasses import dataclass, field

from loguru import logger


@dataclass
class FilterResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


class RuleFilter:
    """Applies deterministic trading rules before allowing a trade."""

    def __init__(self, config) -> None:
        self._cfg = config

    def evaluate(self, df, llm_signal: str, filter_cfg=None) -> FilterResult:
        """
        Run all deterministic checks.

        Args:
            df: DataFrame with OHLCV columns + computed indicators.
            llm_signal: "BUY", "SELL", or "HOLD" from the LLM.
            filter_cfg: Optional config-like object with threshold fields
                (rsi_overbought, rsi_oversold, macd_buffer, ema_buffer_pct,
                ignore_trend_on_oversold, ema_fast).  When None, self._cfg
                is used — this is the default for live trading.

        Returns:
            FilterResult with allowed=True only if every check passes.
        """
        cfg = filter_cfg if filter_cfg is not None else self._cfg

        # Rule 1 — fast exit: HOLD always blocked
        if llm_signal == "HOLD":
            return FilterResult(allowed=False, reasons=["LLM signal is HOLD"])

        reasons: list[str] = []
        checks: list[bool] = []
        last = df.iloc[-1]

        # ── Rule 2: RSI extreme territory ────────────────────────────────
        rsi = float(last.get("rsi", 50))
        if llm_signal == "BUY" and rsi >= cfg.rsi_overbought:
            reasons.append(
                f"RSI={rsi:.1f} is overbought (>= {cfg.rsi_overbought})"
            )
            checks.append(False)
        elif llm_signal == "SELL" and rsi <= cfg.rsi_oversold:
            reasons.append(
                f"RSI={rsi:.1f} is oversold (<= {cfg.rsi_oversold})"
            )
            checks.append(False)
        else:
            checks.append(True)

        # ── Mean-reversion skip: oversold BUY bypasses MACD + EMA ────────
        skip_trend = (
            cfg.ignore_trend_on_oversold
            and llm_signal == "BUY"
            and rsi <= cfg.rsi_oversold
        )

        # ── Rule 3: MACD histogram direction ─────────────────────────────
        macd_hist = float(last.get("macd_hist", 0))
        if skip_trend:
            checks.append(True)
        elif llm_signal == "BUY" and macd_hist <= -cfg.macd_buffer:
            reasons.append(
                f"MACD histogram {macd_hist:.6f} <= -{cfg.macd_buffer} — not bullish"
            )
            checks.append(False)
        elif llm_signal == "SELL" and macd_hist >= cfg.macd_buffer:
            reasons.append(
                f"MACD histogram {macd_hist:.6f} >= {cfg.macd_buffer} — not bearish"
            )
            checks.append(False)
        else:
            checks.append(True)

        # ── Rule 4: Price vs fast EMA ─────────────────────────────────────
        price = float(last["close"])
        ema_fast_val = float(last.get(f"ema_{cfg.ema_fast}", price))
        if skip_trend:
            checks.append(True)
        elif llm_signal == "BUY" and price < ema_fast_val * (1 - cfg.ema_buffer_pct):
            reasons.append(
                f"Price {price:.2f} < EMA{cfg.ema_fast} {ema_fast_val:.2f} "
                f"(buffer {cfg.ema_buffer_pct:.4f})"
            )
            checks.append(False)
        elif llm_signal == "SELL" and price > ema_fast_val * (1 + cfg.ema_buffer_pct):
            reasons.append(
                f"Price {price:.2f} > EMA{cfg.ema_fast} {ema_fast_val:.2f} "
                f"(buffer {cfg.ema_buffer_pct:.4f})"
            )
            checks.append(False)
        else:
            checks.append(True)

        # ── Rule 5: Sufficient data for reliable indicators ───────────────
        valid_rsi_count = int(df["rsi"].notna().sum())
        if valid_rsi_count < 20:
            reasons.append(
                f"Insufficient indicator data ({valid_rsi_count} valid RSI values, need 20)"
            )
            checks.append(False)
        else:
            checks.append(True)

        allowed = all(checks)
        if allowed:
            logger.info(f"Rule filter PASSED for {llm_signal}")
        else:
            logger.info(f"Rule filter BLOCKED {llm_signal}: {'; '.join(reasons)}")

        return FilterResult(allowed=allowed, reasons=reasons)
