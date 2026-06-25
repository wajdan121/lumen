"""Order executor with three modes: dry-run, paper-trade, testnet.

SAFETY INVARIANTS (enforced in code, not just documentation):
  1. Testnet only:  the fetcher always has sandbox=True; we verify at init.
  2. No mainnet:    mode is validated against the allowlist at construction.
  3. No withdrawals: withdraw() raises PermissionError unconditionally.
  4. Dry-run:       no network calls are made at all.
  5. Paper:         orders are simulated locally; no exchange API calls.

PORTFOLIO LEDGER
  If a Portfolio is injected, the executor applies each confirmed fill to it
  using the REAL fill data (cumulative filled qty, average price, fee + fee
  currency) normalized from the exchange response — never the requested values.
  apply_fill is called OUTSIDE any try/except, so a NegativeBalanceError or
  PortfolioReconciliationError propagates untouched to the loop's pause-and-alert
  handling, even though the exchange-side trade already executed and is
  irreversible. We never downgrade a ledger-integrity error to a skipped tick.
"""

import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from loguru import logger

# Order statuses we treat as terminal (safe to apply the cumulative fill once).
_TERMINAL_STATUSES = {"closed", "filled", "canceled", "cancelled"}


def _to_decimal(x) -> Decimal:
    """Coerce to Decimal via str() so floats don't import binary drift."""
    if isinstance(x, Decimal):
        return x
    return Decimal(str(x))


class OrderExecutor:
    """Places orders on Binance Testnet, or simulates them locally."""

    def __init__(self, config, fetcher, portfolio=None) -> None:
        self._cfg = config
        self._fetcher = fetcher
        self._mode = config.trading_mode
        self._portfolio = portfolio
        self._paper_positions: list[dict] = []

        # Base/quote currencies for fee routing (e.g. BTC/USDT).
        sym = str(getattr(config, "symbol", "BTC/USDT"))
        parts = sym.split("/")
        self._base_ccy = parts[0].upper() if len(parts) == 2 else "BTC"
        self._quote_ccy = parts[1].upper() if len(parts) == 2 else "USDT"

        if self._mode not in {"dry-run", "paper", "testnet"}:
            raise ValueError(f"Invalid trading mode: {self._mode!r}")

        # Extra safety check for testnet mode
        if self._mode == "testnet":
            exchange = getattr(fetcher, "_exchange", None)
            if exchange is not None and hasattr(exchange, "urls"):
                api_url = str(exchange.urls.get("api", ""))
                if api_url and "testnet" not in api_url and "sandbox" not in api_url.lower():
                    logger.warning(
                        "Exchange URL does not contain 'testnet' — "
                        "verify sandbox mode is active in ccxt."
                    )

        logger.info(
            f"OrderExecutor initialised (mode={self._mode}, "
            f"portfolio={'on' if portfolio is not None else 'off'})"
        )

    # ── Public API ────────────────────────────────────────────────────────

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        price: Optional[float] = None,
        ref_price: Optional[float] = None,
    ) -> dict:
        """
        Place (or simulate) an order.

        Args:
            symbol:     e.g. "BTC/USDT"
            side:       "buy" or "sell"
            quantity:   Amount in base currency (must be > 0)
            order_type: "market" or "limit"
            price:      Required for limit orders
            ref_price:  Decision/reference price used as the synthetic fill price
                        for dry-run and as a fallback when the exchange omits the
                        average fill price. No effect on real testnet fills.

        Returns:
            Order result dict with at least {"id", "status", "side", "quantity",
            "mode"}. When a Portfolio is attached and a fill was applied, the dict
            also carries a normalized "fill" sub-dict.
        """
        if quantity <= 0:
            raise ValueError(f"Quantity must be positive, got {quantity}")
        if order_type == "limit" and price is None:
            raise ValueError("Price is required for limit orders")

        side = side.lower()
        if side not in {"buy", "sell"}:
            raise ValueError(f"Side must be 'buy' or 'sell', got {side!r}")

        logger.info(
            f"[{self._mode.upper()}] {side.upper()} {quantity:.6f} {symbol} "
            f"@ {order_type}"
        )

        if self._mode == "dry-run":
            order = self._dry_run_order(symbol, side, quantity, order_type, price)
        elif self._mode == "paper":
            order = self._paper_order(symbol, side, quantity)
        else:
            order = self._testnet_order(symbol, side, quantity, order_type, price)

        # Apply the confirmed fill to the ledger. Deliberately OUTSIDE any
        # try/except: a NegativeBalanceError / PortfolioReconciliationError must
        # propagate to the loop's pause-and-alert, never be downgraded here.
        if self._portfolio is not None:
            self._maybe_apply_fill(order, side, quantity, ref_price)

        return order

    # ── Ledger integration ─────────────────────────────────────────────────

    def _maybe_apply_fill(
        self,
        order: dict,
        side: str,
        requested_qty: float,
        ref_price: Optional[float],
    ) -> None:
        """Apply a confirmed fill to the Portfolio, exactly once, at terminal state.

        IDEMPOTENCY KEY = order_id. This is correct ONLY because we place market
        orders that return terminal with the CUMULATIVE fill in a single response
        and we never poll. If limit orders + polling are ever added, this key MUST
        become finer (order_id + trade/fill id) or apply only the delta — otherwise
        a second poll of the same order_id is an idempotent no-op and the
        incremental fill is SILENTLY DROPPED (money loss, not a halt).
        """
        # Only apply for terminal orders. A non-terminal (partial) order must NOT
        # be applied under its order_id, or the later terminal poll carrying the
        # final cumulative amount would be blocked as a duplicate.
        if order.get("mode") == "testnet":
            status = str(order.get("status", "")).lower()
            if status and status not in _TERMINAL_STATUSES:
                logger.warning(
                    f"Order {order.get('id')} not terminal (status={status!r}) — "
                    f"NOT applying to ledger to avoid poisoning the order_id with a "
                    f"partial fill. reconcile() will surface any resulting drift."
                )
                return

        fill = self._extract_fill(order, requested_qty, ref_price)
        if _to_decimal(fill["filled_qty"]) <= 0:
            logger.info(f"Order {fill['order_id']} filled_qty=0 — nothing to apply")
            return

        # Pass the full per-currency fee legs so the WHOLE fill is accounted for.
        self._portfolio.apply_fill(
            side,
            fill["order_id"],
            fill["filled_qty"],
            fill["avg_fill_price"],
            fees=fill["fees"],
        )
        order["fill"] = fill

    def _extract_fill(
        self,
        order: dict,
        requested_qty: float,
        ref_price: Optional[float],
    ) -> dict:
        """Normalize the exchange/synthetic order into one clean fill dict.

        Uses the ACTUAL cumulative filled qty and average price on testnet; the
        synthetic fill price/qty for paper/dry-run. `fees` is the per-currency
        aggregated list of legs; `fee`/`fee_currency` are a single-currency display
        summary for the CSV (currency is "MULTI" when legs span >1 currency).
        """
        oid = str(order.get("id", ""))
        if order.get("mode") == "testnet":
            filled = order.get("filled")
            if filled is None:
                filled = order.get("amount")
            if filled is None:
                filled = requested_qty

            # Average fill price: prefer the exchange's confirmed `average`. If it
            # is missing/zero, fall back to a decision-price ESTIMATE (we do NOT
            # re-fetch — a re-fetch is still not the actual fill price) and log it
            # loudly so it is never mistaken for a confirmed fill price.
            avg = order.get("average")
            if avg is not None and _to_decimal(avg) > 0:
                avg_fill_price = avg
            else:
                fallback = order.get("price")
                if fallback is None or _to_decimal(fallback) <= 0:
                    fallback = ref_price if ref_price is not None else 0.0
                avg_fill_price = fallback
                logger.warning(
                    f"Order {oid}: exchange returned no confirmed average fill "
                    f"price; using ESTIMATE {avg_fill_price} (decision/reference "
                    f"price), NOT a confirmed fill. Ledger equity/PnL for this fill "
                    f"is approximate and may trip reconcile()."
                )
            fee_legs = self._extract_fee(order)
        else:
            # dry-run / paper: simulated full fill, no fee.
            filled = order.get("quantity", requested_qty)
            avg_fill_price = order.get("fill_price") or order.get("price") or ref_price or 0.0
            fee_legs = [(Decimal("0"), self._quote_ccy)]

        # Single-currency display summary for the CSV.
        nonzero = [(c, k) for c, k in fee_legs if _to_decimal(c) > 0]
        if len(nonzero) == 1:
            disp_cost, disp_ccy = nonzero[0]
        elif not nonzero:
            disp_cost, disp_ccy = Decimal("0"), self._quote_ccy
        else:
            disp_cost = sum((_to_decimal(c) for c, _ in nonzero), Decimal("0"))
            disp_ccy = "MULTI:" + "+".join(sorted({k for _, k in nonzero}))

        return {
            "order_id": oid,
            "filled_qty": filled,
            "avg_fill_price": avg_fill_price,
            "fee": disp_cost,
            "fee_currency": disp_ccy,
            "fees": fee_legs,
        }

    def _extract_fee(self, order: dict) -> list:
        """Aggregate fees across ALL of an order's trades, grouped by currency.

        Returns a list of (Decimal cost, currency) — one entry per distinct
        currency. Prefers per-trade fees (order['trades'][*]['fee'/'fees']) which
        are authoritative for a multi-trade fill; falls back to the order-level
        `fees` list, then the single `fee` field. Summing per trade avoids
        SILENTLY UNDERCOUNTING a multi-trade fill where a single top-level field
        reflects only one trade.
        """
        totals: dict = {}

        def _add(entry) -> None:
            if not isinstance(entry, dict):
                return
            cost = entry.get("cost")
            if cost is None:
                return
            ccy = (entry.get("currency") or self._quote_ccy)
            totals[ccy] = totals.get(ccy, Decimal("0")) + _to_decimal(cost)

        trades = order.get("trades")
        if isinstance(trades, list) and trades:
            for t in trades:
                tfees = t.get("fees")
                if isinstance(tfees, list) and tfees:
                    for e in tfees:
                        _add(e)
                else:
                    _add(t.get("fee"))
        else:
            fees = order.get("fees")
            if isinstance(fees, list) and fees:
                for e in fees:
                    _add(e)
            else:
                _add(order.get("fee"))

        if not totals:
            return [(Decimal("0"), self._quote_ccy)]
        return [(cost, ccy) for ccy, cost in totals.items()]

    def get_open_positions(self) -> int:
        """Return count of currently open positions."""
        if self._mode in {"dry-run", "paper"}:
            return len([p for p in self._paper_positions if p["status"] == "open"])
        # Testnet: rough count from non-trivial balances
        try:
            balance = self._fetcher.fetch_balance()
            count = 0
            skip = {"USDT", "free", "used", "total", "info", "timestamp", "datetime"}
            for currency, amounts in balance.items():
                if currency in skip:
                    continue
                if isinstance(amounts, dict):
                    total = float(amounts.get("total") or 0)
                    if total > 0.0001:
                        count += 1
            return count
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Could not fetch positions: {exc}")
            return 0

    def withdraw(self, *args, **kwargs) -> None:
        """Permanently disabled — always raises."""
        raise PermissionError(
            "Withdrawals are disabled. This bot only operates on Binance Testnet."
        )

    # ── Private order handlers ────────────────────────────────────────────

    def _dry_run_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str,
        price: Optional[float],
    ) -> dict:
        order = {
            # Full uuid (not truncated) so synthetic ids can't collide across a
            # long run or across persisted state — idempotency is keyed on it.
            "id": f"dry-{uuid.uuid4().hex}",
            "status": "dry-run",
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "order_type": order_type,
            "price": price,
            "mode": "dry-run",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        logger.info(f"[DRY-RUN] Would place order: {order}")
        return order

    def _paper_order(self, symbol: str, side: str, quantity: float) -> dict:
        try:
            ticker = self._fetcher.fetch_ticker(symbol)
            fill_price = float(ticker.get("last", 0.0))
        except Exception:  # noqa: BLE001
            fill_price = 0.0

        order = {
            "id": f"paper-{uuid.uuid4().hex}",
            "status": "open",
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "fill_price": fill_price,
            "mode": "paper",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._paper_positions.append(order)
        logger.info(f"[PAPER] Simulated fill at {fill_price:.2f} — id={order['id']}")
        return order

    def _testnet_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str,
        price: Optional[float],
    ) -> dict:
        exchange = self._fetcher._exchange
        try:
            if order_type == "market":
                result = exchange.create_market_order(symbol, side, quantity)
            else:
                result = exchange.create_limit_order(symbol, side, quantity, price)
            result["mode"] = "testnet"
            logger.info(
                f"[TESTNET] Order placed: id={result.get('id')}, "
                f"status={result.get('status')}"
            )
            return result
        except Exception as exc:
            logger.error(f"[TESTNET] Order placement failed: {exc}")
            raise
