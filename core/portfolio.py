"""Portfolio — the single source of truth for cash (USDT) and position (BTC).

This ledger owns the account balances. Position sizing reads from it, and the
ONLY way balances change is `apply_fill`, called by the order executor with the
REAL fill data (filled qty, fill price, fee) from the exchange response — never
the requested/intended values.

Money and quantities are stored as `Decimal` (constructed from `str`) so there
is no binary-float drift. Persistence is an atomic write (temp file + os.replace)
so a crash mid-write cannot corrupt the state file.

THREAD-SAFETY / CONCURRENCY HAZARD
----------------------------------
In platform mode (`start_platform.py`) the technical-bot thread and the news-agent
thread share ONE OrderExecutor and therefore ONE Portfolio, running concurrently
on the same account. An `RLock` makes each individual method call atomic so the
balances and the applied-order-id set cannot be corrupted by interleaving.

HOWEVER: the sequence `can_afford() -> place_order() -> apply_fill()` is NOT atomic
across the order placement (another thread can apply a fill in between). Both the
technical bot and the news pipeline call `can_afford` before placing, but the gap
means a fill can still attempt to drive a balance negative under simultaneous
operation. By design `apply_fill` then HALTS loudly (raises) rather than silently
clamping, consistent with the reconciliation policy: a violation means our logic
is wrong and we want to see it.

RECONCILIATION POLICY
---------------------
`reconcile()` compares the ledger to the exchange's reported balances. On any drift
beyond tolerance it logs both numbers loudly and RAISES (halt-and-alert) for ALL
modes. We deliberately do NOT auto-correct: a mismatch means our fill-application
logic is wrong, and healing it away would hide the bug.

FEE CURRENCY
------------
Binance spot charges fees in the quote asset (USDT), the base asset (BTC — common
on market BUYs), or BNB. `apply_fill` deducts the fee from the asset it is ACTUALLY
charged in (per the exchange's `fee.currency`). A fee in an untracked asset (e.g.
BNB) is NOT silently deducted from USDT.

IMPORTANT: reconcile() compares ONLY base/quote (BTC/USDT) balances, so an
untracked-asset fee is INVISIBLE to it — it touches neither the ledger nor the
exchange's BTC/USDT balance. The loud apply_fill WARNING (with order_id, amount,
currency) and the trades.csv `fee_currency` column are therefore the ONLY audit
trail for such fees. There is no later automatic catch.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Optional, Union

from loguru import logger

# 28 digits of precision is plenty for crypto money/qty arithmetic.
getcontext().prec = 28

Number = Union[int, float, str, Decimal]

# Default reconciliation tolerances (absolute, per-asset).
DEFAULT_USDT_TOLERANCE = Decimal("0.01")        # 1 cent
DEFAULT_BTC_TOLERANCE = Decimal("0.00000001")   # 1 satoshi


def _d(x: Number) -> Decimal:
    """Coerce to Decimal via str() so floats don't import binary drift."""
    if isinstance(x, Decimal):
        return x
    return Decimal(str(x))


class PortfolioReconciliationError(RuntimeError):
    """Raised on ledger/exchange drift beyond tolerance — halt-and-alert.

    The trading loop treats this as a ledger-integrity failure: pause trading
    and alert (startup → refuse to start), never silently continue.
    """


class NegativeBalanceError(ValueError):
    """Raised when a confirmed fill would drive a balance negative.

    Subclasses ValueError so generic callers still catch it, but gives the
    trading loop a precise type to distinguish a ledger-integrity halt from a
    transient tick error. Treated the same as a reconciliation failure:
    pause-and-alert, do NOT skip (the fill already happened on the exchange).
    """


def clip_quantity(
    qty: Number,
    price: Number,
    filters: dict,
) -> tuple[Decimal, Optional[str]]:
    """Apply exchange lot-size / min-notional filters to a desired quantity.

    Pure function (no network) so it is unit-testable with synthetic filters.

    Args:
        qty:     Desired base-currency quantity.
        price:   Price used for the min-notional check.
        filters: dict with optional keys:
                   amount_min  — minimum order quantity
                   amount_step — quantity step/lot size (floored toward zero)
                   cost_min    — minimum notional (qty * price)

    Returns:
        (clipped_qty, reason). If the order is not placeable, clipped_qty is
        Decimal("0") and reason explains why; otherwise reason is None.
    """
    q = _d(qty)
    p = _d(price)

    step = filters.get("amount_step")
    if step is not None:
        step_d = _d(step)
        if step_d > 0:
            # Floor to the nearest valid lot step.
            q = (q // step_d) * step_d

    if q <= 0:
        return Decimal("0"), "quantity rounded to zero by lot step"

    amount_min = filters.get("amount_min")
    if amount_min is not None and q < _d(amount_min):
        return Decimal("0"), f"quantity {q} below min lot size {amount_min}"

    cost_min = filters.get("cost_min")
    if cost_min is not None and (q * p) < _d(cost_min):
        return Decimal("0"), f"notional {q * p} below min notional {cost_min}"

    return q, None


class Portfolio:
    """Authoritative ledger of cash (USDT) and position (BTC)."""

    def __init__(
        self,
        usdt: Number,
        btc: Number,
        *,
        start_usdt: Optional[Number] = None,
        start_btc: Optional[Number] = None,
        state_file: Optional[Union[str, Path]] = None,
        applied_order_ids: Optional[list[str]] = None,
        base_ccy: str = "BTC",
        quote_ccy: str = "USDT",
        day_start_equity: Optional[Number] = None,
        day_start_date: str = "",
        entry_price: Optional[Number] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.base_ccy = base_ccy.upper()
        self.quote_ccy = quote_ccy.upper()
        self.usdt: Decimal = _d(usdt)
        self.btc: Decimal = _d(btc)
        self.start_usdt: Decimal = _d(start_usdt) if start_usdt is not None else self.usdt
        self.start_btc: Decimal = _d(start_btc) if start_btc is not None else self.btc
        self.state_file: Optional[str] = str(state_file) if state_file else None
        self._applied: set[str] = set(applied_order_ids or [])
        # Daily PnL anchor — equity snapshot at the first observation of each
        # UTC day. Rolled over by daily_pnl_pct().
        self.day_start_equity: Optional[Decimal] = (
            _d(day_start_equity) if day_start_equity is not None else None
        )
        self.day_start_date: str = day_start_date or ""
        # Average entry price of the open position (None when flat) — drives
        # the deterministic SL/TP exit check. Maintained by apply_fill.
        self.entry_price: Optional[Decimal] = (
            _d(entry_price) if entry_price is not None else None
        )

    # ── Mutation (the ONLY balance-changing path) ─────────────────────────

    def apply_fill(
        self,
        side: str,
        order_id: str,
        filled_qty: Number,
        filled_price: Number,
        fee: Number = 0,
        fee_currency: Optional[str] = None,
        fees: Optional[list] = None,
    ) -> bool:
        """Apply a confirmed exchange fill to the ledger.

        Idempotent by `order_id`: a retry or a re-read of the log is a no-op.
        Uses the ACTUAL filled qty/price/fee from the exchange — never the
        requested values.

        Fees: a single market order can fill across MULTIPLE trades, each with
        its own fee, possibly in different currencies. Pass `fees` as a list of
        (cost, currency) legs (already aggregated per currency by the caller) to
        account for the WHOLE fill — summing across trades, not just one field.
        The single `fee` / `fee_currency` params remain for backward compatibility
        and are used only when `fees` is None.

        Fee currency matters: Binance spot charges the fee in the quote asset
        (USDT), the base asset (BTC — common on market BUYs), or BNB. Each leg is
        deducted from the asset it is ACTUALLY charged in. A leg in an untracked
        asset (e.g. BNB) is NOT silently deducted from USDT — it is logged loudly
        (order_id + amount + currency). reconcile() can NOT catch it (it compares
        only base/quote), so that WARNING and the trades.csv fee_currency column
        are the only audit trail.

        HALTS (raises NegativeBalanceError) if the fill would drive a balance
        negative. This is the atomic backstop for the can_afford/apply_fill
        TOCTOU window (see module docstring): even if two concurrent callers
        both pass can_afford, the second fill that would overdraw halts here
        rather than corrupting the balance.

        Returns:
            True if the fill was applied, False if it was a duplicate no-op.
        """
        with self._lock:
            oid = str(order_id)
            if not oid:
                raise ValueError("apply_fill requires a non-empty order_id for idempotency")

            if oid in self._applied:
                logger.info(f"Fill {oid} already applied — skipping (idempotent no-op)")
                return False

            side_l = str(side).lower()
            if side_l not in {"buy", "sell"}:
                raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")

            q = _d(filled_qty)
            px = _d(filled_price)
            if q < 0 or px < 0:
                raise ValueError(
                    f"filled_qty/filled_price must be non-negative "
                    f"(got qty={q}, price={px})"
                )

            # Normalize fees into a list of (Decimal cost, CCY) legs.
            if fees is not None:
                fee_legs = []
                for cost, ccy in fees:
                    c = _d(cost)
                    if c < 0:
                        raise ValueError(f"fee cost must be non-negative, got {c} {ccy}")
                    if c > 0:
                        fee_legs.append((c, str(ccy or self.quote_ccy).upper()))
            else:
                f = _d(fee)
                if f < 0:
                    raise ValueError(f"fee must be non-negative, got {f}")
                fee_legs = [(f, (fee_currency or self.quote_ccy).upper())] if f > 0 else []

            # Trade leg.
            if side_l == "buy":
                new_usdt = self.usdt - (q * px)
                new_btc = self.btc + q
            else:  # sell
                new_usdt = self.usdt + (q * px)
                new_btc = self.btc - q

            # Fee legs — each deducted from the asset it is ACTUALLY charged in.
            for cost, ccy in fee_legs:
                if ccy == self.quote_ccy:
                    new_usdt -= cost
                elif ccy == self.base_ccy:
                    new_btc -= cost
                else:
                    # reconcile() compares only base/quote, so it can NOT catch
                    # this. This log line + the trades.csv fee_currency column
                    # are the ONLY audit trail — include order_id/amount/currency.
                    logger.warning(
                        f"UNTRACKED FEE — order_id={oid} amount={cost} currency={ccy}: "
                        f"fee asset is not tracked by the ledger "
                        f"({self.base_ccy}/{self.quote_ccy}) and was NOT deducted. "
                        f"reconcile() will not catch this; auditable only via this "
                        f"log and the trades.csv fee_currency column."
                    )

            # Invariant 1: balances never go negative. Halt loudly.
            if new_usdt < 0 or new_btc < 0:
                logger.error("PORTFOLIO INVARIANT VIOLATION — fill would go negative — HALTING")
                logger.error(
                    f"  fill {oid}: {side_l} qty={q} price={px} fees={fee_legs}"
                )
                logger.error(f"  usdt {self.usdt} -> {new_usdt}")
                logger.error(f"  btc  {self.btc} -> {new_btc}")
                raise NegativeBalanceError(
                    f"Fill {oid} would violate non-negative balance invariant: "
                    f"usdt={new_usdt}, btc={new_btc}"
                )

            # Position entry tracking (drives the SL/TP exit check).
            # BUY: set on first entry, weighted-average when adding. SELL:
            # entry unchanged (realizing, not re-pricing). Position → 0 clears.
            new_entry = self.entry_price
            if side_l == "buy" and q > 0:
                if self.btc <= 0 or self.entry_price is None:
                    if self.btc > 0 and self.entry_price is None:
                        logger.info(
                            f"Fill {oid}: pre-existing position {self.btc} had no "
                            f"recorded entry — entry price starts at this fill ({px})"
                        )
                    new_entry = px
                else:
                    new_entry = (self.btc * self.entry_price + q * px) / (self.btc + q)
            if new_btc <= 0:
                new_entry = None

            self.usdt = new_usdt
            self.btc = new_btc
            self.entry_price = new_entry
            self._applied.add(oid)
            logger.info(
                f"Applied fill {oid}: {side_l} {q} @ {px} (fees {fee_legs}) → "
                f"usdt={self.usdt} btc={self.btc}"
            )
            self.save()
            return True

    # ── Pre-trade check ───────────────────────────────────────────────────

    def can_afford(self, side: str, qty: Number, price: Number) -> bool:
        """Return True if the account can place this order BEFORE placing it.

        BUY  needs usdt >= qty * price.   SELL needs btc >= qty.
        Note: fee headroom is not pre-reserved (testnet fees are negligible);
        the actual fee is accounted for in apply_fill.
        """
        with self._lock:
            side_l = str(side).lower()
            q = _d(qty)
            px = _d(price)
            if side_l == "buy":
                return self.usdt >= (q * px)
            if side_l == "sell":
                return self.btc >= q
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")

    # ── Reporting ─────────────────────────────────────────────────────────

    def snapshot(self, price: Number) -> dict:
        """Return {usdt, btc, equity} where equity = usdt + btc * price."""
        with self._lock:
            px = _d(price)
            return {
                "usdt": self.usdt,
                "btc": self.btc,
                "equity": self.usdt + (self.btc * px),
            }

    def daily_pnl_pct(self, price: Number) -> float:
        """Return today's equity change as a fraction (e.g. -0.03 = down 3%).

        Equity-based (usdt + btc*price), so it captures UNREALIZED drawdown on
        a held position — a CSV aggregation of realized trades cannot. The
        day-start equity anchor is persisted in the state file and rolled over
        on the first observation of each UTC day. Idempotent within a day.

        Returns 0.0 when no anchor exists yet (first-ever call sets one).
        """
        with self._lock:
            px = _d(price)
            equity = self.usdt + (self.btc * px)
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

            if self.day_start_date != today or self.day_start_equity is None:
                self.day_start_date = today
                self.day_start_equity = equity
                self.save()
                logger.info(
                    f"Daily PnL anchor set for {today}: equity={equity}"
                )
                return 0.0

            if self.day_start_equity <= 0:
                return 0.0

            return float(
                (equity - self.day_start_equity) / self.day_start_equity
            )

    # ── Persistence (atomic) ──────────────────────────────────────────────

    def save(self) -> None:
        """Atomically persist state: write a temp file, fsync, then os.replace."""
        with self._lock:
            if not self.state_file:
                return
            path = Path(self.state_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "version": 1,
                "usdt": str(self.usdt),
                "btc": str(self.btc),
                "start_usdt": str(self.start_usdt),
                "start_btc": str(self.start_btc),
                "applied_order_ids": sorted(self._applied),
                "day_start_equity": (
                    str(self.day_start_equity)
                    if self.day_start_equity is not None
                    else None
                ),
                "day_start_date": self.day_start_date,
                "entry_price": (
                    str(self.entry_price) if self.entry_price is not None else None
                ),
            }
            fd, tmp = tempfile.mkstemp(
                dir=str(path.parent), prefix=".portfolio.", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, indent=2)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise

    @classmethod
    def load(cls, state_file: Union[str, Path]) -> "Portfolio":
        """Load a Portfolio from a JSON state file."""
        path = Path(state_file)
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(
            usdt=data["usdt"],
            btc=data["btc"],
            start_usdt=data.get("start_usdt"),
            start_btc=data.get("start_btc"),
            state_file=str(state_file),
            applied_order_ids=data.get("applied_order_ids", []),
            day_start_equity=data.get("day_start_equity"),
            day_start_date=data.get("day_start_date", ""),
            entry_price=data.get("entry_price"),
        )

    @classmethod
    def load_or_init(
        cls,
        *,
        state_file: Union[str, Path],
        start_usdt: Number,
        start_btc: Number,
    ) -> "Portfolio":
        """Load the ledger if the state file exists; otherwise initialize from
        START_USDT/START_BTC and persist it. Logs which path it took."""
        path = Path(state_file)
        if path.exists():
            p = cls.load(state_file)
            logger.info(
                f"Loaded portfolio from {state_file}: usdt={p.usdt} btc={p.btc}"
            )
            return p
        p = cls(
            usdt=start_usdt,
            btc=start_btc,
            start_usdt=start_usdt,
            start_btc=start_btc,
            state_file=str(state_file),
        )
        logger.info(
            f"No portfolio state at {state_file} — initialised from "
            f"START_USDT={start_usdt} START_BTC={start_btc}"
        )
        p.save()
        return p

    # ── Reconciliation (halt-and-alert) ───────────────────────────────────

    def reconcile(
        self,
        exchange_usdt: Number,
        exchange_btc: Number,
        price: Number,
        *,
        usdt_tolerance: Number = DEFAULT_USDT_TOLERANCE,
        btc_tolerance: Number = DEFAULT_BTC_TOLERANCE,
    ) -> None:
        """Compare the ledger to exchange ground truth and HALT on drift.

        POLICY (all modes): on any drift beyond tolerance, log both numbers
        loudly and raise PortfolioReconciliationError. We do NOT auto-correct —
        a mismatch means our fill logic is wrong and we want to see it.

        Caller is responsible for fetching the exchange balances (kept out of
        this method so it stays pure and unit-testable).
        """
        with self._lock:
            ex_usdt = _d(exchange_usdt)
            ex_btc = _d(exchange_btc)
            px = _d(price)
            d_usdt = (self.usdt - ex_usdt).copy_abs()
            d_btc = (self.btc - ex_btc).copy_abs()

            if d_usdt > _d(usdt_tolerance) or d_btc > _d(btc_tolerance):
                ledger_eq = self.usdt + (self.btc * px)
                exch_eq = ex_usdt + (ex_btc * px)
                logger.error("PORTFOLIO RECONCILIATION DRIFT DETECTED — HALTING")
                logger.error(
                    f"  USDT   ledger={self.usdt}  exchange={ex_usdt}  Δ={d_usdt}"
                )
                logger.error(
                    f"  BTC    ledger={self.btc}  exchange={ex_btc}  Δ={d_btc}"
                )
                logger.error(
                    f"  EQUITY ledger={ledger_eq}  exchange={exch_eq}"
                )
                raise PortfolioReconciliationError(
                    f"Ledger/exchange drift beyond tolerance: "
                    f"usdt Δ{d_usdt}, btc Δ{d_btc}"
                )

            logger.info(
                f"Reconciliation OK: usdt={self.usdt} btc={self.btc} "
                f"(within tolerance)"
            )
