"""FastAPI monitoring dashboard.

Provides a minimal web UI for observing and controlling the
multi-agent trading platform.

Endpoints:
  GET  /              — Dashboard (HTML)
  GET  /api/status    — JSON summary
  GET  /api/signals   — Recent signals
  GET  /api/trades    — Recent trades
  GET  /api/blocked   — Blocked trades
  GET  /api/pending   — Pending confirmations
  GET  /api/logs      — Recent log entries
  POST /api/news-agent/start   — Start news agent
  POST /api/news-agent/stop    — Stop news agent
  POST /api/news-agent/scan    — Trigger manual scan
  POST /api/trading/pause      — Pause trading
  POST /api/trading/resume     — Resume trading
  POST /api/confirm/{trade_id} — Confirm a pending trade
  POST /api/reject/{trade_id}  — Reject a pending trade
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from core.state import PlatformState

_TEMPLATE_DIR = Path(__file__).parent / "templates"

app = FastAPI(
    title="Lumen",
    description="Multi-agent Binance Testnet trading platform dashboard",
    version="1.0.0",
)

# ── State and agent references (set by platform bootstrap) ──────────

_state = PlatformState()

# These will be set by the platform bootstrap code
_news_agent = None
_news_agent_missing_reason: str = "set_news_agent() was never called — platform may not have started"
_trade_pipeline = None


def set_news_agent(agent, *, unavailable_reason: str = "") -> None:
    """Register the NewsAgent instance.  Pass unavailable_reason when agent is None
    so that the API can return a human-readable explanation instead of a generic 503."""
    global _news_agent, _news_agent_missing_reason
    _news_agent = agent
    if agent is None:
        _news_agent_missing_reason = unavailable_reason or "News agent is not configured"
    else:
        _news_agent_missing_reason = ""


def set_trade_pipeline(pipeline) -> None:
    global _trade_pipeline
    _trade_pipeline = pipeline


# ── HTML Dashboard ───────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    template_path = _TEMPLATE_DIR / "dashboard.html"
    html = template_path.read_text(encoding="utf-8")
    return HTMLResponse(content=html)


# ── JSON API ─────────────────────────────────────────────────────────

@app.get("/api/status")
async def api_status():
    return _state.get_dashboard_summary()


@app.get("/api/portfolio")
async def api_portfolio():
    """Ledger snapshot (cash / position / equity / daily PnL).

    Returns 200 with {"available": false} until the first tick populates it —
    simpler for the 5s poller than a 503 (503s are for control endpoints).
    """
    snap = _state.get_portfolio_snapshot()
    if not snap:
        return {"available": False}
    return snap


@app.get("/api/tech-signals")
async def api_tech_signals(limit: int = 20):
    """Technical bot per-tick decisions (kept separate from news /api/signals)."""
    signals = _state.get_recent_signals(limit)
    return [
        {
            "timestamp": s.timestamp.isoformat(),
            "signal": s.signal.value,
            "confidence": s.confidence,
            "reasoning": s.reasoning,
            "source": s.source,
        }
        for s in signals
    ]


@app.get("/api/signals")
async def api_signals(limit: int = 20):
    signals = _state.get_news_signals(limit)
    return [
        {
            "asset": s.asset,
            "direction": s.direction.value,
            "confidence": s.confidence,
            "reason": s.reason,
            "time_horizon": s.time_horizon.value,
            "requires_confirmation": s.requires_confirmation,
            "headlines": s.headlines[:3],
        }
        for s in signals
    ]


@app.get("/api/trades")
async def api_trades(limit: int = 20):
    trades = _state.get_recent_trades(limit)
    return [
        {
            "id": t.id,
            "timestamp": t.timestamp.isoformat(),
            "source": t.source,
            "symbol": t.symbol,
            "direction": t.direction.value,
            "quantity": t.quantity,
            "price": t.price,
            "confidence": t.confidence,
            "reasoning": t.reasoning,
            "status": t.status.value,
            "order_id": t.order_id,
            "mode": t.mode,
        }
        for t in trades
    ]


@app.get("/api/blocked")
async def api_blocked(limit: int = 20):
    blocked = _state.get_blocked_trades(limit)
    return [
        {
            "id": t.id,
            "timestamp": t.timestamp.isoformat(),
            "source": t.source,
            "symbol": t.symbol,
            "direction": t.direction.value,
            "confidence": t.confidence,
            "reasoning": t.reasoning,
            "status": t.status.value,
            "block_reasons": t.block_reasons,
        }
        for t in blocked
    ]


@app.get("/api/pending")
async def api_pending():
    pending = _state.get_pending_confirmations()
    return [
        {
            "trade_id": k,
            "symbol": v.trade.symbol,
            "direction": v.trade.direction.value,
            "confidence": v.trade.confidence,
            "reasoning": v.trade.reasoning,
            "resolved": v.resolved,
        }
        for k, v in pending.items()
    ]


@app.get("/api/logs")
async def api_logs(limit: int = 50):
    logs = _state.get_logs(limit)
    return [
        {
            "timestamp": e.timestamp.isoformat(),
            "level": e.level,
            "source": e.source,
            "message": e.message,
        }
        for e in logs
    ]


# ── Control endpoints ────────────────────────────────────────────────

@app.post("/api/news-agent/start")
async def news_agent_start():
    if _news_agent is None:
        return JSONResponse(
            status_code=503,
            content={"error": "News agent not available", "reason": _news_agent_missing_reason},
        )
    _news_agent.start()
    return {"status": "started"}


@app.post("/api/news-agent/stop")
async def news_agent_stop():
    if _news_agent is None:
        return JSONResponse(
            status_code=503,
            content={"error": "News agent not available", "reason": _news_agent_missing_reason},
        )
    _news_agent.stop()
    return {"status": "stopped"}


@app.post("/api/news-agent/scan")
async def news_agent_scan():
    if _news_agent is None:
        return JSONResponse(
            status_code=503,
            content={"error": "News agent not available", "reason": _news_agent_missing_reason},
        )
    signal = _news_agent.scan_once()
    if signal:
        return {
            "status": "signal_found",
            "signal": {
                "asset": signal.asset,
                "direction": signal.direction.value,
                "confidence": signal.confidence,
                "reason": signal.reason,
            },
        }
    return {"status": "no_signal"}


@app.post("/api/trading/pause")
async def trading_pause():
    _state.trading_enabled = False
    _state.add_log("INFO", "ui", "Trading paused via UI")
    return {"trading_enabled": False}


@app.post("/api/trading/resume")
async def trading_resume():
    _state.trading_enabled = True
    _state.add_log("INFO", "ui", "Trading resumed via UI")
    return {"trading_enabled": True}


@app.post("/api/confirm/{trade_id}")
async def confirm_trade(trade_id: str):
    if _trade_pipeline is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Trade pipeline not configured"},
        )
    result = _trade_pipeline.confirm_trade(trade_id)
    if result:
        return {"status": "confirmed", "trade_id": trade_id}
    return JSONResponse(
        status_code=404,
        content={"error": f"Trade {trade_id} not found or already resolved"},
    )


@app.post("/api/reject/{trade_id}")
async def reject_trade(trade_id: str):
    if _trade_pipeline is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Trade pipeline not configured"},
        )
    result = _trade_pipeline.reject_trade(trade_id)
    if result:
        return {"status": "rejected", "trade_id": trade_id}
    return JSONResponse(
        status_code=404,
        content={"error": f"Trade {trade_id} not found or already resolved"},
    )
