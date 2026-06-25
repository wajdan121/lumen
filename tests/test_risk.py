"""Unit tests for the risk manager."""

import pytest
from unittest.mock import MagicMock

from risk.manager import RiskManager


@pytest.fixture
def config():
    cfg = MagicMock()
    cfg.risk_pct = 0.02
    cfg.max_daily_loss_pct = 0.05
    cfg.max_positions = 1
    return cfg


@pytest.fixture
def risk(config):
    return RiskManager(config)


class TestPositionSizing:
    def test_correct_calculation(self, risk):
        qty = risk.calculate_position_size(free_balance=1_000.0, price=50_000.0)
        expected = 1_000.0 * 0.02 / 50_000.0
        assert abs(qty - expected) < 1e-12

    def test_zero_balance_returns_zero(self, risk):
        qty = risk.calculate_position_size(free_balance=0.0, price=50_000.0)
        assert qty == 0.0

    def test_negative_balance_returns_zero(self, risk):
        qty = risk.calculate_position_size(free_balance=-100.0, price=50_000.0)
        assert qty == 0.0

    def test_zero_price_raises(self, risk):
        with pytest.raises(ValueError, match="positive"):
            risk.calculate_position_size(free_balance=1_000.0, price=0.0)

    def test_negative_price_raises(self, risk):
        with pytest.raises(ValueError, match="positive"):
            risk.calculate_position_size(free_balance=1_000.0, price=-1.0)

    def test_scales_with_balance(self, risk):
        qty_small = risk.calculate_position_size(1_000.0, 50_000.0)
        qty_large = risk.calculate_position_size(2_000.0, 50_000.0)
        assert abs(qty_large - qty_small * 2) < 1e-12

    def test_scales_with_price(self, risk):
        qty_low = risk.calculate_position_size(1_000.0, 10_000.0)
        qty_high = risk.calculate_position_size(1_000.0, 20_000.0)
        assert abs(qty_low - qty_high * 2) < 1e-12


class TestDailyLossLimit:
    def test_no_loss_allowed(self, risk):
        assert risk.check_daily_loss_limit(0.0) is True

    def test_small_loss_allowed(self, risk):
        assert risk.check_daily_loss_limit(-0.02) is True

    def test_exactly_at_limit_allowed(self, risk):
        # -0.05 == -max_daily_loss_pct, so still within limit
        assert risk.check_daily_loss_limit(-0.05) is True

    def test_just_over_limit_blocked(self, risk):
        assert risk.check_daily_loss_limit(-0.0501) is False

    def test_large_loss_blocked(self, risk):
        assert risk.check_daily_loss_limit(-0.20) is False

    def test_profit_always_allowed(self, risk):
        assert risk.check_daily_loss_limit(0.15) is True


class TestMaxPositions:
    def test_zero_positions_allows_new(self, risk):
        assert risk.check_max_positions(0) is True

    def test_at_limit_blocks(self, risk):
        assert risk.check_max_positions(1) is False

    def test_above_limit_blocks(self, risk):
        assert risk.check_max_positions(5) is False


class TestCanTrade:
    def test_all_checks_pass(self, risk):
        allowed, reason = risk.can_trade(
            daily_pnl_pct=0.0, open_positions=0, side="BUY"
        )
        assert allowed is True
        assert reason == ""

    def test_daily_loss_blocks(self, risk):
        allowed, reason = risk.can_trade(
            daily_pnl_pct=-0.10, open_positions=0, side="BUY"
        )
        assert allowed is False
        assert "loss" in reason.lower()

    def test_max_positions_blocks_buy(self, risk):
        allowed, reason = risk.can_trade(
            daily_pnl_pct=0.0, open_positions=1, side="BUY"
        )
        assert allowed is False
        assert "position" in reason.lower()

    def test_max_positions_does_not_block_sell(self, risk):
        """SELL orders should not be gated by max-positions."""
        allowed, _ = risk.can_trade(
            daily_pnl_pct=0.0, open_positions=1, side="SELL"
        )
        assert allowed is True

    def test_case_insensitive_side(self, risk):
        allowed, _ = risk.can_trade(
            daily_pnl_pct=0.0, open_positions=0, side="buy"
        )
        assert allowed is True
