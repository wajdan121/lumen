"""Unit tests for LLM signal response parsing (no network, no API key)."""

import pytest

from strategy.llm_signal import _parse_response


def test_valid_json_parses():
    out = _parse_response('{"signal": "BUY", "reasoning": "up", "confidence": 0.8}')
    assert out == {"signal": "BUY", "reasoning": "up", "confidence": 0.8}


def test_json_embedded_in_prose():
    raw = 'Sure! Here is my analysis:\n{"signal": "sell", "reasoning": "down", "confidence": 0.7}\nHope that helps.'
    out = _parse_response(raw)
    assert out["signal"] == "SELL"          # case-normalized
    assert out["confidence"] == 0.7


def test_no_json_raises_value_error():
    with pytest.raises(ValueError):
        _parse_response("I cannot answer that.")
    with pytest.raises(ValueError):
        _parse_response("")


def test_invalid_signal_defaults_to_hold():
    out = _parse_response('{"signal": "SHORT", "confidence": 0.9}')
    assert out["signal"] == "HOLD"


def test_confidence_clamped_to_unit_interval():
    assert _parse_response('{"signal":"BUY","confidence": 3.5}')["confidence"] == 1.0
    assert _parse_response('{"signal":"BUY","confidence": -2}')["confidence"] == 0.0


def test_missing_confidence_defaults_to_half():
    assert _parse_response('{"signal":"BUY"}')["confidence"] == 0.5


def test_non_numeric_confidence_raises():
    # Raised here, caught by get_signal's blanket handler → HOLD upstream.
    with pytest.raises((ValueError, TypeError)):
        _parse_response('{"signal":"BUY","confidence":"very high"}')


def test_reasoning_truncated_to_200_chars():
    long = "x" * 500
    out = _parse_response(f'{{"signal":"HOLD","reasoning":"{long}"}}')
    assert len(out["reasoning"]) == 200
