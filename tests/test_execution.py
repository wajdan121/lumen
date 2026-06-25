"""Unit tests for the order executor."""

import pytest
from unittest.mock import MagicMock

from execution.trader import OrderExecutor


def _make_executor(mode: str, fill_price: float = 50_000.0) -> OrderExecutor:
    config = MagicMock()
    config.trading_mode = mode
    fetcher = MagicMock()
    fetcher.fetch_ticker.return_value = {"last": fill_price}
    return OrderExecutor(config, fetcher)


# ── Dry-run mode ───────────────────────────────────────────────────────────

class TestDryRun:
    def test_returns_order_dict(self):
        order = _make_executor("dry-run").place_order("BTC/USDT", "buy", 0.001)
        assert isinstance(order, dict)
        assert order["status"] == "dry-run"
        assert order["mode"] == "dry-run"
        assert order["side"] == "buy"
        assert order["quantity"] == pytest.approx(0.001)

    def test_id_present(self):
        order = _make_executor("dry-run").place_order("BTC/USDT", "buy", 0.001)
        assert "id" in order
        assert order["id"].startswith("dry-")

    def test_no_network_calls(self):
        ex = _make_executor("dry-run")
        ex.place_order("BTC/USDT", "buy", 0.001)
        ex._fetcher.fetch_ticker.assert_not_called()

    def test_sell_order(self):
        order = _make_executor("dry-run").place_order("BTC/USDT", "sell", 0.001)
        assert order["side"] == "sell"


# ── Paper-trade mode ───────────────────────────────────────────────────────

class TestPaperTrade:
    def test_fill_price_from_ticker(self):
        ex = _make_executor("paper", fill_price=45_000.0)
        order = ex.place_order("BTC/USDT", "buy", 0.002)
        assert order["fill_price"] == 45_000.0
        assert order["mode"] == "paper"
        assert order["status"] == "open"

    def test_position_count_increments(self):
        ex = _make_executor("paper")
        assert ex.get_open_positions() == 0
        ex.place_order("BTC/USDT", "buy", 0.001)
        assert ex.get_open_positions() == 1
        ex.place_order("BTC/USDT", "buy", 0.001)
        assert ex.get_open_positions() == 2

    def test_id_starts_with_paper(self):
        order = _make_executor("paper").place_order("BTC/USDT", "buy", 0.001)
        assert order["id"].startswith("paper-")


# ── Safety checks ──────────────────────────────────────────────────────────

class TestSafety:
    def test_withdraw_always_raises(self):
        for mode in ("dry-run", "paper"):
            ex = _make_executor(mode)
            with pytest.raises(PermissionError, match="disabled"):
                ex.withdraw("BTC", 1.0, "any-address")

    def test_invalid_side_raises(self):
        with pytest.raises(ValueError, match="buy.*sell"):
            _make_executor("dry-run").place_order("BTC/USDT", "long", 0.001)

    def test_zero_quantity_raises(self):
        with pytest.raises(ValueError, match="positive"):
            _make_executor("dry-run").place_order("BTC/USDT", "buy", 0.0)

    def test_negative_quantity_raises(self):
        with pytest.raises(ValueError, match="positive"):
            _make_executor("dry-run").place_order("BTC/USDT", "buy", -1.0)

    def test_limit_order_without_price_raises(self):
        with pytest.raises(ValueError, match="Price"):
            _make_executor("dry-run").place_order(
                "BTC/USDT", "buy", 0.001, order_type="limit"
            )

    def test_invalid_mode_raises_at_construction(self):
        config = MagicMock()
        config.trading_mode = "MAINNET"
        with pytest.raises(ValueError, match="Invalid trading mode"):
            OrderExecutor(config, MagicMock())
