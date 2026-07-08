"""Tests for PlatformState — portfolio snapshot, bounded deques, summary."""

import pytest

from core.state import AgentStatus, PlatformState
from models.signals import Direction, TradingSignal


@pytest.fixture(autouse=True)
def reset_platform_state():
    PlatformState._instance = None
    yield
    PlatformState._instance = None


def test_singleton_identity():
    assert PlatformState() is PlatformState()


def test_portfolio_snapshot_roundtrip_and_timestamp():
    state = PlatformState()
    assert state.get_portfolio_snapshot() == {}   # empty until first set

    state.set_portfolio_snapshot(
        {"available": True, "usdt": 950.0, "btc": 0.01, "equity": 1460.0,
         "daily_pnl_pct": -0.02}
    )
    snap = state.get_portfolio_snapshot()
    assert snap["available"] is True
    assert snap["usdt"] == 950.0
    assert snap["equity"] == 1460.0
    assert "updated_at" in snap                    # stamped automatically


def test_portfolio_snapshot_returns_copy():
    state = PlatformState()
    state.set_portfolio_snapshot({"available": True, "usdt": 1.0})
    snap = state.get_portfolio_snapshot()
    snap["usdt"] = 999.0
    assert state.get_portfolio_snapshot()["usdt"] == 1.0  # internal untouched


def test_signals_deque_is_bounded():
    state = PlatformState()
    for i in range(150):
        state.add_signal(TradingSignal(
            signal=Direction.HOLD, confidence=0.5,
            reasoning=f"tick {i}", source="technical_bot",
        ))
    all_signals = state.get_recent_signals(limit=500)
    assert len(all_signals) == 100                 # maxlen honored
    assert all_signals[0].reasoning == "tick 149"  # newest first


def test_dashboard_summary_shape():
    state = PlatformState()
    state.technical_bot_status = AgentStatus.RUNNING
    summary = state.get_dashboard_summary()
    for key in (
        "technical_bot_status", "news_agent_status", "trading_enabled",
        "trades_today", "pending_confirmations", "recent_signals_count",
        "recent_trades_count", "blocked_trades_count",
    ):
        assert key in summary
    assert summary["technical_bot_status"] == "running"
