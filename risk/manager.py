"""Deterministic risk management.

No LLM involved. All maths is straightforward arithmetic.
"""

from loguru import logger


class RiskManager:
    """Computes position sizes and enforces risk limits."""

    def __init__(self, config) -> None:
        self._cfg = config

    def calculate_position_size(self, free_balance: float, price: float) -> float:
        """
        Return the quantity (base currency units) to trade.

        Uses a fixed percentage of free balance as notional risk capital.

        Raises:
            ValueError: if price <= 0.
        """
        if price <= 0:
            raise ValueError(f"Price must be positive, got {price}")
        if free_balance <= 0:
            logger.warning("Free balance is zero or negative — position size = 0")
            return 0.0

        notional = free_balance * self._cfg.risk_pct
        quantity = notional / price
        logger.debug(
            f"Position size: {quantity:.6f} units "
            f"(balance={free_balance:.2f}, price={price:.2f}, "
            f"risk={self._cfg.risk_pct:.1%})"
        )
        return quantity

    def check_daily_loss_limit(self, daily_pnl_pct: float) -> bool:
        """Return True if the daily loss limit has NOT been breached."""
        if daily_pnl_pct < -self._cfg.max_daily_loss_pct:
            logger.warning(
                f"Daily loss limit breached: {daily_pnl_pct:.1%} < "
                f"-{self._cfg.max_daily_loss_pct:.1%}"
            )
            return False
        return True

    def check_max_positions(self, open_positions: int) -> bool:
        """Return True if we can open one more position."""
        if open_positions >= self._cfg.max_positions:
            logger.info(
                f"Max positions reached ({open_positions}/{self._cfg.max_positions})"
            )
            return False
        return True

    def can_trade(
        self,
        daily_pnl_pct: float,
        open_positions: int,
        side: str,
    ) -> tuple[bool, str]:
        """
        Run all risk checks.

        Returns:
            (True, "") if trading is allowed, or (False, reason) otherwise.
        """
        if not self.check_daily_loss_limit(daily_pnl_pct):
            return False, "Daily loss limit reached"

        # Only BUY orders consume a new position slot.
        if side.upper() == "BUY" and not self.check_max_positions(open_positions):
            return False, "Max open positions reached"

        return True, ""
