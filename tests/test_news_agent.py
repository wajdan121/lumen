"""Tests for the news agent's safety helpers and scan cycle (offline)."""

import pytest

from agents.news_agent import (
    AssetCooldown,
    HeadlineDeduplicator,
    NarrativeDeduplicator,
    NewsAgent,
)
from core.state import PlatformState


@pytest.fixture(autouse=True)
def reset_platform_state():
    PlatformState._instance = None
    yield
    PlatformState._instance = None


# ── Helper classes ────────────────────────────────────────────────────────

def test_headline_dedup_flags_repeats():
    d = HeadlineDeduplicator(ttl_seconds=3600)
    assert d.is_duplicate("Bitcoin breaks 70k") is False
    assert d.is_duplicate("Bitcoin breaks 70k") is True
    assert d.is_duplicate("  bitcoin BREAKS 70K ") is True   # normalized


def test_headline_dedup_ttl_expiry():
    # Negative TTL → every stored entry is already expired on the next check.
    d = HeadlineDeduplicator(ttl_seconds=-1)
    assert d.is_duplicate("x") is False
    assert d.is_duplicate("x") is False                       # expired, re-admitted


def test_asset_cooldown():
    c = AssetCooldown(cooldown_seconds=3600)
    assert c.is_on_cooldown("BTCUSDT") is False
    c.record_signal("BTCUSDT")
    assert c.is_on_cooldown("BTCUSDT") is True
    assert c.is_on_cooldown("ETHUSDT") is False               # per-asset


def test_narrative_dedup_keyed_by_asset_and_reason():
    n = NarrativeDeduplicator(ttl_seconds=3600)
    assert n.is_duplicate_narrative("etf inflows", "BTCUSDT") is False
    assert n.is_duplicate_narrative("etf inflows", "BTCUSDT") is True
    assert n.is_duplicate_narrative("etf inflows", "ETHUSDT") is False


# ── Scan cycle with a stub provider ───────────────────────────────────────

class _StubProvider:
    def __init__(self, response):
        self._response = response

    def provider_name(self):
        return "stub"

    def model_name(self):
        return "stub-model"

    def complete(self, **kwargs):
        return dict(self._response)


class _Cfg:
    news_min_confidence = 0.65
    news_scan_interval_seconds = 300
    news_asset_cooldown_seconds = 900


def _agent(response, headlines, on_signal=None):
    return NewsAgent(
        llm_provider=_StubProvider(response),
        config=_Cfg(),
        news_fetcher=lambda: list(headlines),
        on_signal=on_signal,
    )


_BUY = {
    "asset": "BTCUSDT", "direction": "BUY", "confidence": 0.9,
    "reason": "etf approved", "time_horizon": "short-term",
    "requires_confirmation": False,
}


def test_scan_cycle_empty_fetch_skips():
    agent = _agent(_BUY, headlines=[])
    assert agent.scan_once() is None


def test_scan_cycle_emits_signal_and_calls_back():
    received = []
    agent = _agent(_BUY, headlines=["ETF approved"], on_signal=received.append)
    signal = agent.scan_once()
    assert signal is not None
    assert signal.asset == "BTCUSDT"
    assert received and received[0] is signal


def test_scan_cycle_all_duplicates_skips():
    agent = _agent(_BUY, headlines=["Same headline"])
    assert agent.scan_once() is not None    # first scan consumes it
    assert agent.scan_once() is None        # second scan: all dupes


def test_low_confidence_suppressed():
    weak = dict(_BUY, confidence=0.4)
    agent = _agent(weak, headlines=["Weak news"])
    assert agent.scan_once() is None


def test_hold_direction_not_actionable():
    hold = dict(_BUY, direction="HOLD", confidence=0.0)
    agent = _agent(hold, headlines=["Nothing happening"])
    assert agent.scan_once() is None


def test_on_signal_exception_swallowed():
    def _boom(sig):
        raise RuntimeError("pipeline exploded")

    agent = _agent(_BUY, headlines=["ETF approved"], on_signal=_boom)
    signal = agent.scan_once()              # must NOT raise
    assert signal is not None
