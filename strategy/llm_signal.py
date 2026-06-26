"""LLM-based signal generator.

Returns BUY / SELL / HOLD as an *advisory suggestion only*.
The output of this module is never acted on directly — it must pass
through `rule_filter.RuleFilter` first.

Uses the Alibaba Cloud Model Studio OpenAI-compatible endpoint (DashScope)
so the openai SDK is used with a custom base_url.
"""

import json
import os
import re
from typing import Literal

import openai
from loguru import logger

Signal = Literal["BUY", "SELL", "HOLD"]

_DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

# The system prompt is stable across all calls.
_SYSTEM_PROMPT = """\
You are a crypto trading signal assistant integrated into a rule-based \
trading system. Your output is advisory only — a separate deterministic \
safety filter reviews your suggestion before any order is placed.

Rules:
1. Respond ONLY with valid JSON matching exactly this schema:
   {"signal": "BUY"|"SELL"|"HOLD", "reasoning": "<one sentence>", "confidence": <0.0-1.0>}
2. When uncertain, return HOLD.
3. Base your analysis solely on the provided market snapshot.
4. Do NOT suggest position sizes, stop-losses, or leverage.
5. Keep reasoning under 100 words.\
"""


class LLMSignalGenerator:
    """Calls the Alibaba Cloud Model Studio API to get a trading signal suggestion."""

    def __init__(self, config) -> None:
        self._api_key = os.getenv("DASHSCOPE_API_KEY", "")
        # No key → no client. get_signal() then short-circuits to HOLD without
        # any network call, so dry-run runs end to end with an empty .env.
        self._client = (
            openai.OpenAI(api_key=self._api_key, base_url=_DASHSCOPE_BASE_URL)
            if self._api_key
            else None
        )
        self._model = config.llm_model
        logger.info(
            f"LLMSignalGenerator initialised (model={self._model}, "
            f"llm={'on' if self._client else 'off — no DASHSCOPE_API_KEY'})"
        )

    def get_signal(self, market_snapshot: dict) -> dict:
        """
        Request a signal from the LLM.

        Returns:
            {"signal": "BUY"|"SELL"|"HOLD", "reasoning": str, "confidence": float}

        On any error, returns HOLD so the safety filter always sees a safe default.
        """
        if self._client is None:
            logger.info("DASHSCOPE_API_KEY not set — skipping LLM call, defaulting to HOLD")
            return {
                "signal": "HOLD",
                "reasoning": "DASHSCOPE_API_KEY not set — no LLM suggestion",
                "confidence": 0.0,
            }
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=256,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Analyse this market snapshot and return your JSON signal:\n\n"
                            + json.dumps(market_snapshot, indent=2)
                        ),
                    },
                ],
            )

            raw_text = (response.choices[0].message.content or "").strip()
            result = _parse_response(raw_text)

            logger.debug(
                f"LLM → {result['signal']} "
                f"(conf={result['confidence']:.2f}) | {result['reasoning']}"
            )
            return result

        except Exception as exc:  # noqa: BLE001
            logger.warning(f"LLM call failed — defaulting to HOLD: {exc}")
            return {
                "signal": "HOLD",
                "reasoning": f"LLM unavailable: {type(exc).__name__}",
                "confidence": 0.0,
            }


def _parse_response(raw: str) -> dict:
    """Extract the JSON signal object from the LLM response text."""
    json_match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if not json_match:
        raise ValueError(f"No JSON object found in LLM response: {raw!r}")

    parsed = json.loads(json_match.group())
    signal = str(parsed.get("signal", "HOLD")).upper().strip()
    if signal not in {"BUY", "SELL", "HOLD"}:
        signal = "HOLD"

    return {
        "signal": signal,
        "reasoning": str(parsed.get("reasoning", ""))[:200],
        "confidence": max(0.0, min(1.0, float(parsed.get("confidence", 0.5)))),
    }


def build_market_snapshot(df, ticker: dict, config) -> dict:
    """Build a sanitised market snapshot dict for the LLM prompt.

    Deliberately excludes account balance and position data so the LLM
    focuses on price action and indicators only.
    """
    last = df.iloc[-1]
    price = float(ticker.get("last", last["close"]))
    change_24h = float(ticker.get("percentage", 0.0))

    snapshot: dict = {
        "symbol": config.symbol,
        "timeframe": config.timeframe,
        "current_price": round(price, 2),
        "change_24h_pct": round(change_24h, 2),
        "rsi_14": round(float(last.get("rsi", 50)), 2),
        "macd_histogram": round(float(last.get("macd_hist", 0)), 6),
        "ema_fast_vs_price": (
            "above" if price > float(last.get(f"ema_{config.ema_fast}", price)) else "below"
        ),
        "ema_slow_vs_price": (
            "above" if price > float(last.get(f"ema_{config.ema_slow}", price)) else "below"
        ),
        "last_5_closes": [round(float(c), 2) for c in df["close"].tail(5).tolist()],
    }

    sma50 = last.get("sma_50")
    sma200 = last.get("sma_200")
    if sma50 is not None and sma200 is not None and not (
        float(sma50) != float(sma50)  # NaN check
    ):
        snapshot["trend"] = (
            "golden_cross" if float(sma50) > float(sma200) else "death_cross"
        )

    return snapshot
