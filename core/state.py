"""Thread-safe shared state for the multi-agent platform.

All agents and the UI read/write through this singleton so there is a
single source of truth for signals, trades, and agent status.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from models.signals import (
    NewsSignal,
    PendingConfirmation,
    TradeRecord,
    TradingSignal,
)


class AgentStatus(str, Enum):
    STOPPED = "stopped"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"


@dataclass
class LogEntry:
    timestamp: datetime
    level: str
    source: str
    message: str


class PlatformState:
    """Centralised, thread-safe platform state.

    All collections are bounded deques to prevent unbounded memory growth.
    """

    _instance: Optional["PlatformState"] = None
    _lock_cls = threading.Lock()

    def __new__(cls) -> "PlatformState":
        with cls._lock_cls:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._init()
            return cls._instance

    def _init(self) -> None:
        self._lock = threading.RLock()

        # Agent statuses
        self._technical_bot_status: AgentStatus = AgentStatus.STOPPED
        self._news_agent_status: AgentStatus = AgentStatus.STOPPED

        # Trading enabled flag (global pause/resume)
        self._trading_enabled: bool = True

        # Bounded collections
        self._recent_signals: deque[TradingSignal] = deque(maxlen=100)
        self._news_signals: deque[NewsSignal] = deque(maxlen=100)
        self._recent_trades: deque[TradeRecord] = deque(maxlen=200)
        self._blocked_trades: deque[TradeRecord] = deque(maxlen=100)
        self._pending_confirmations: dict[str, PendingConfirmation] = {}
        self._log_entries: deque[LogEntry] = deque(maxlen=500)

        # Counters
        self._trades_today: int = 0
        self._trades_today_date: str = ""

        # Portfolio snapshot for the UI (floats only — JSON-safe)
        self._portfolio_snapshot: dict = {}

    # ── Agent status ─────────────────────────────────────────────────

    @property
    def technical_bot_status(self) -> AgentStatus:
        with self._lock:
            return self._technical_bot_status

    @technical_bot_status.setter
    def technical_bot_status(self, value: AgentStatus) -> None:
        with self._lock:
            self._technical_bot_status = value

    @property
    def news_agent_status(self) -> AgentStatus:
        with self._lock:
            return self._news_agent_status

    @news_agent_status.setter
    def news_agent_status(self, value: AgentStatus) -> None:
        with self._lock:
            self._news_agent_status = value

    @property
    def trading_enabled(self) -> bool:
        with self._lock:
            return self._trading_enabled

    @trading_enabled.setter
    def trading_enabled(self, value: bool) -> None:
        with self._lock:
            self._trading_enabled = value

    # ── Signals ──────────────────────────────────────────────────────

    def add_signal(self, signal: TradingSignal) -> None:
        with self._lock:
            self._recent_signals.appendleft(signal)

    def get_recent_signals(self, limit: int = 20) -> list[TradingSignal]:
        with self._lock:
            return list(self._recent_signals)[:limit]

    def add_news_signal(self, signal: NewsSignal) -> None:
        with self._lock:
            self._news_signals.appendleft(signal)

    def get_news_signals(self, limit: int = 20) -> list[NewsSignal]:
        with self._lock:
            return list(self._news_signals)[:limit]

    # ── Trades ───────────────────────────────────────────────────────

    def add_trade(self, trade: TradeRecord) -> None:
        with self._lock:
            self._recent_trades.appendleft(trade)

    def get_recent_trades(self, limit: int = 20) -> list[TradeRecord]:
        with self._lock:
            return list(self._recent_trades)[:limit]

    def add_blocked_trade(self, trade: TradeRecord) -> None:
        with self._lock:
            self._blocked_trades.appendleft(trade)

    def get_blocked_trades(self, limit: int = 20) -> list[TradeRecord]:
        with self._lock:
            return list(self._blocked_trades)[:limit]

    # ── Daily trade counter ──────────────────────────────────────────

    def increment_trades_today(self) -> int:
        with self._lock:
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if self._trades_today_date != today:
                self._trades_today = 0
                self._trades_today_date = today
            self._trades_today += 1
            return self._trades_today

    def get_trades_today(self) -> int:
        with self._lock:
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if self._trades_today_date != today:
                self._trades_today = 0
                self._trades_today_date = today
            return self._trades_today

    # ── Portfolio snapshot (for the UI) ──────────────────────────────

    def set_portfolio_snapshot(self, snapshot: dict) -> None:
        """Store a JSON-safe copy of the ledger snapshot, stamped updated_at.

        Callers convert Decimals to floats BEFORE calling — the UI serializes
        this dict directly.
        """
        with self._lock:
            snap = dict(snapshot)
            snap["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._portfolio_snapshot = snap

    def get_portfolio_snapshot(self) -> dict:
        with self._lock:
            return dict(self._portfolio_snapshot)

    # ── Pending confirmations ────────────────────────────────────────

    def add_pending_confirmation(self, trade_id: str, pc: PendingConfirmation) -> None:
        with self._lock:
            self._pending_confirmations[trade_id] = pc

    def resolve_confirmation(self, trade_id: str, resolution: str) -> Optional[PendingConfirmation]:
        with self._lock:
            pc = self._pending_confirmations.get(trade_id)
            if pc and not pc.resolved:
                pc.resolved = True
                pc.resolution = resolution
                return pc
            return None

    def get_pending_confirmations(self) -> dict[str, PendingConfirmation]:
        with self._lock:
            return {
                k: v for k, v in self._pending_confirmations.items()
                if not v.resolved
            }

    # ── Logging ──────────────────────────────────────────────────────

    def add_log(self, level: str, source: str, message: str) -> None:
        with self._lock:
            self._log_entries.appendleft(
                LogEntry(
                    timestamp=datetime.now(timezone.utc),
                    level=level,
                    source=source,
                    message=message,
                )
            )

    def get_logs(self, limit: int = 50) -> list[LogEntry]:
        with self._lock:
            return list(self._log_entries)[:limit]

    # ── Summary for UI ───────────────────────────────────────────────

    def get_dashboard_summary(self) -> dict:
        with self._lock:
            return {
                "technical_bot_status": self._technical_bot_status.value,
                "news_agent_status": self._news_agent_status.value,
                "trading_enabled": self._trading_enabled,
                "trades_today": self.get_trades_today(),
                "pending_confirmations": len(self.get_pending_confirmations()),
                "recent_signals_count": len(self._recent_signals),
                "recent_trades_count": len(self._recent_trades),
                "blocked_trades_count": len(self._blocked_trades),
            }
