"""Structured signal and trade models used across agents.

All models use Pydantic for validation so LLM outputs are parsed
into typed objects with guaranteed field constraints.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Direction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class TimeHorizon(str, Enum):
    SCALP = "scalp"
    SHORT_TERM = "short-term"
    MEDIUM_TERM = "medium-term"
    LONG_TERM = "long-term"


class TradeStatus(str, Enum):
    PENDING_CONFIRMATION = "pending_confirmation"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    EXECUTED = "executed"
    BLOCKED = "blocked"
    EXPIRED = "expired"


class NewsSignal(BaseModel):
    """Structured output expected from the LLM news analysis."""

    asset: str = Field(..., description="Trading pair e.g. BTCUSDT")
    direction: Direction
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., max_length=500)
    time_horizon: TimeHorizon = TimeHorizon.SHORT_TERM
    requires_confirmation: bool = True
    headlines: list[str] = Field(default_factory=list)
    source_id: str = ""

    @field_validator("asset")
    @classmethod
    def normalise_asset(cls, v: str) -> str:
        return v.upper().replace("-", "").replace("_", "")

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(v, 4)


class TradingSignal(BaseModel):
    """Unified signal used across both technical and news agents."""

    signal: Direction
    confidence: float = Field(0.5, ge=0.0, le=1.0)
    reasoning: str = ""
    source: str = "unknown"  # "technical_bot" | "news_agent"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TradeRecord(BaseModel):
    """Record of a trade decision (executed or blocked)."""

    id: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = "unknown"
    symbol: str = ""
    direction: Direction = Direction.HOLD
    quantity: float = 0.0
    price: float = 0.0
    confidence: float = 0.0
    reasoning: str = ""
    status: TradeStatus = TradeStatus.PENDING_CONFIRMATION
    block_reasons: list[str] = Field(default_factory=list)
    order_id: str = ""
    mode: str = "paper"


class PendingConfirmation(BaseModel):
    """A trade awaiting manual confirmation via Telegram."""

    trade: TradeRecord
    telegram_message_id: Optional[int] = None
    expires_at: Optional[datetime] = None
    resolved: bool = False
    resolution: Optional[str] = None  # "confirmed" | "rejected" | "expired"
