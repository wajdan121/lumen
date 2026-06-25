"""Manual smoke test for the LLM signal generator.

Calls the Qwen API three times (BUY / SELL / HOLD scenarios),
logs the raw model response each time, then verifies that
_parse_response() extracts the expected signal.

Usage:
    python test_signals.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

import openai
from loguru import logger

from strategy.llm_signal import _DASHSCOPE_BASE_URL, _SYSTEM_PROMPT, _parse_response

# ── Scenarios designed to bias the model toward each signal ───────────────

SCENARIOS = [
    {
        "label": "BUY scenario",
        "expected": "BUY",
        "snapshot": {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "current_price": 65_000.00,
            "change_24h_pct": 3.5,
            "rsi_14": 42.0,           # recovering from oversold, not overbought
            "macd_histogram": 0.085,  # positive momentum
            "ema_fast_vs_price": "below",  # price above fast EMA — bullish
            "ema_slow_vs_price": "below",  # price above slow EMA — bullish
            "last_5_closes": [63_000, 63_500, 64_000, 64_500, 65_000],
            "trend": "golden_cross",
        },
    },
    {
        "label": "SELL scenario",
        "expected": "SELL",
        "snapshot": {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "current_price": 62_000.00,
            "change_24h_pct": -4.2,
            "rsi_14": 72.0,            # overbought
            "macd_histogram": -0.092,  # negative momentum
            "ema_fast_vs_price": "above",  # price below fast EMA — bearish
            "ema_slow_vs_price": "above",  # price below slow EMA — bearish
            "last_5_closes": [66_000, 65_000, 64_000, 63_000, 62_000],
            "trend": "death_cross",
        },
    },
    {
        "label": "HOLD scenario",
        "expected": "HOLD",
        "snapshot": {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "current_price": 64_000.00,
            "change_24h_pct": 0.1,
            "rsi_14": 51.0,           # neutral RSI
            "macd_histogram": 0.001,  # flat — no conviction
            "ema_fast_vs_price": "below",
            "ema_slow_vs_price": "above",  # mixed EMA signals
            "last_5_closes": [63_800, 64_100, 63_900, 64_200, 64_000],
            "trend": "golden_cross",
        },
    },
]


def call_qwen(client: openai.OpenAI, model: str, snapshot: dict) -> tuple[str, dict]:
    """Make one API call; return (raw_text, parsed_result)."""
    response = client.chat.completions.create(
        model=model,
        max_tokens=256,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Analyse this market snapshot and return your JSON signal:\n\n"
                    + json.dumps(snapshot, indent=2)
                ),
            },
        ],
    )
    raw_text = (response.choices[0].message.content or "").strip()
    parsed = _parse_response(raw_text)
    return raw_text, parsed


def main() -> None:
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    model = os.getenv("LLM_MODEL", "qwen-max")

    if not api_key:
        logger.error("DASHSCOPE_API_KEY is not set — aborting.")
        sys.exit(1)

    client = openai.OpenAI(api_key=api_key, base_url=_DASHSCOPE_BASE_URL)
    logger.info(f"Model  : {model}")
    logger.info(f"Endpoint: {_DASHSCOPE_BASE_URL}")

    passed = 0
    failed = 0

    for scenario in SCENARIOS:
        label    = scenario["label"]
        expected = scenario["expected"]
        snapshot = scenario["snapshot"]

        logger.info("")
        logger.info("─" * 60)
        logger.info(f"Scenario : {label}")
        logger.info(f"Expected : {expected}")

        try:
            raw_text, parsed = call_qwen(client, model, snapshot)

            logger.info(f"Raw response:\n{raw_text}")
            logger.info(
                f"Parsed   → signal={parsed['signal']!r}  "
                f"confidence={parsed['confidence']:.2f}  "
                f"reasoning={parsed['reasoning']!r}"
            )

            if parsed["signal"] == expected:
                logger.success(f"PASS — signal matches expected ({expected})")
                passed += 1
            else:
                logger.warning(
                    f"MISMATCH — expected {expected!r}, got {parsed['signal']!r}"
                )
                failed += 1

        except Exception as exc:
            logger.error(f"Call failed: {exc}")
            failed += 1

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"Results: {passed}/{len(SCENARIOS)} passed")
    if failed:
        logger.warning(
            "Mismatches are not necessarily bugs — the model may legitimately "
            "disagree with the scenario framing."
        )
    else:
        logger.success("All signals matched expectations.")


if __name__ == "__main__":
    main()
