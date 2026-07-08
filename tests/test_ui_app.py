"""FastAPI endpoint tests via TestClient — no server, no network."""

import pytest
from fastapi.testclient import TestClient

import ui.app as uiapp
from core.state import PlatformState
from models.signals import Direction, TradingSignal


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """Reset the PlatformState singleton AND rebind ui.app's module-level ref."""
    PlatformState._instance = None
    monkeypatch.setattr(uiapp, "_state", PlatformState())
    uiapp.set_news_agent(None, unavailable_reason="not configured in tests")
    uiapp.set_trade_pipeline(None)
    yield
    PlatformState._instance = None


@pytest.fixture()
def client():
    return TestClient(uiapp.app)


def test_status_shape(client):
    data = client.get("/api/status").json()
    for key in ("technical_bot_status", "news_agent_status", "trading_enabled",
                "trades_today", "pending_confirmations", "blocked_trades_count"):
        assert key in data


def test_portfolio_unavailable_then_available(client):
    assert client.get("/api/portfolio").json() == {"available": False}

    uiapp._state.set_portfolio_snapshot(
        {"available": True, "usdt": 950.0, "btc": 0.01,
         "equity": 1460.0, "daily_pnl_pct": -0.02}
    )
    data = client.get("/api/portfolio").json()
    assert data["available"] is True
    assert data["equity"] == 1460.0
    assert "updated_at" in data


def test_tech_signals_endpoint(client):
    uiapp._state.add_signal(TradingSignal(
        signal=Direction.BUY, confidence=0.8,
        reasoning="momentum", source="technical_bot",
    ))
    data = client.get("/api/tech-signals").json()
    assert len(data) == 1
    assert data[0]["signal"] == "BUY"
    assert data[0]["source"] == "technical_bot"
    assert "timestamp" in data[0]


def test_news_signals_endpoint_empty(client):
    assert client.get("/api/signals").json() == []


def test_news_agent_endpoints_503_with_reason(client):
    for path in ("/api/news-agent/start", "/api/news-agent/stop", "/api/news-agent/scan"):
        res = client.post(path)
        assert res.status_code == 503
        body = res.json()
        assert body["error"] == "News agent not available"
        assert body["reason"] == "not configured in tests"


def test_pause_resume_flips_trading_enabled(client):
    assert uiapp._state.trading_enabled is True
    assert client.post("/api/trading/pause").json() == {"trading_enabled": False}
    assert uiapp._state.trading_enabled is False
    assert client.post("/api/trading/resume").json() == {"trading_enabled": True}
    assert uiapp._state.trading_enabled is True


def test_confirm_reject_503_without_pipeline(client):
    assert client.post("/api/confirm/abc").status_code == 503
    assert client.post("/api/reject/abc").status_code == 503


def test_confirm_unknown_trade_404(client):
    class _Pipeline:
        def confirm_trade(self, trade_id):
            return None

        def reject_trade(self, trade_id):
            return None

    uiapp.set_trade_pipeline(_Pipeline())
    assert client.post("/api/confirm/nope").status_code == 404
    assert client.post("/api/reject/nope").status_code == 404
