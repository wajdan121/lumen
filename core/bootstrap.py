"""Shared bootstrap glue for the Portfolio ledger.

core/portfolio.py is deliberately network-free (reconcile() takes balances,
it never fetches them). The helpers here connect the ledger to a fetcher and
config, and are shared by both entry points (main.py and start_platform.py).
"""

from __future__ import annotations

from core.portfolio import Portfolio


def split_symbol(symbol: str) -> tuple:
    """Split "BTC/USDT" into ("BTC", "USDT"); fall back to the default pair."""
    parts = str(symbol).split("/")
    if len(parts) == 2:
        return parts[0].upper(), parts[1].upper()
    return "BTC", "USDT"


def exchange_balances(fetcher, base: str, quote: str) -> tuple:
    """Return (quote_total, base_total) from the exchange balance dict."""
    bal = fetcher.fetch_balance()

    def _tot(ccy: str) -> float:
        entry = bal.get(ccy) or {}
        return float(entry.get("total") or 0.0)

    return _tot(quote), _tot(base)


def reconcile_with_exchange(portfolio, fetcher, cfg, ref_price: float) -> None:
    """Reconcile the ledger against the exchange. Testnet only — see .env.example.

    In dry-run/paper there is no authoritative exchange balance to compare
    against (simulated fills never move the real balance), so we skip.
    Raises PortfolioReconciliationError on drift (halt-and-alert).
    """
    if cfg.trading_mode != "testnet":
        return
    base, quote = split_symbol(cfg.symbol)
    ex_usdt, ex_btc = exchange_balances(fetcher, base, quote)
    portfolio.reconcile(ex_usdt, ex_btc, ref_price)


def build_portfolio(cfg) -> Portfolio:
    """Load-or-init the ledger from config and set its tracked pair."""
    base, quote = split_symbol(cfg.symbol)
    portfolio = Portfolio.load_or_init(
        state_file=cfg.portfolio_state_file,
        start_usdt=cfg.start_usdt,
        start_btc=cfg.start_btc,
    )
    portfolio.base_ccy, portfolio.quote_ccy = base, quote
    return portfolio
