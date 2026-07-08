"""Rebuild the Portfolio ledger by replaying a LEGACY (pre-ledger) trades.csv.

Usage:
    python scripts/rebuild_portfolio.py --start-usdt 1000 --start-btc 0.5
    python scripts/rebuild_portfolio.py --csv records/trades_legacy_pre_ledger.csv \
        --start-usdt 1000 --start-btc 0.5 --write

Replays only executed rows (filter_passed == True with a non-empty order_id)
through Portfolio.apply_fill, so blocked/HOLD decision rows are ignored and
the ledger's idempotency/invariants hold during the replay.

DOCUMENTED APPROXIMATIONS (accepted for seeding historical state):
  - fee = 0            (the legacy schema has no fee column)
  - fill price = decision price  (no avg_fill_price column either)

Import discipline: stdlib + core.portfolio ONLY. Do NOT import
strategy.technical_runner here — it transitively pulls pandas via
indicators.technical, and this script must run in a bare environment.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Allow running as `python scripts/rebuild_portfolio.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.portfolio import NegativeBalanceError, Portfolio  # noqa: E402

# The legacy 11-column schema, re-declared locally (see import discipline above).
LEGACY_CSV_FIELDS = [
    "timestamp", "mode", "symbol", "side",
    "quantity", "price",
    "llm_confidence", "llm_reasoning",
    "filter_passed", "filter_reasons",
    "order_id",
]


def replay(csv_path: Path, start_usdt: str, start_btc: str) -> tuple[Portfolio, int, int]:
    """Replay the legacy CSV. Returns (portfolio, rows_applied, rows_skipped)."""
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != LEGACY_CSV_FIELDS:
            print(
                f"ERROR: {csv_path} does not have the legacy 11-column header.\n"
                f"  expected: {LEGACY_CSV_FIELDS}\n"
                f"  found:    {reader.fieldnames}",
                file=sys.stderr,
            )
            sys.exit(1)
        rows = list(reader)

    portfolio = Portfolio(
        usdt=start_usdt, btc=start_btc,
        start_usdt=start_usdt, start_btc=start_btc,
        state_file=None,  # dry replay — no partial writes
    )

    applied = 0
    skipped = 0
    for i, row in enumerate(rows, start=2):  # 1-based + header line
        side = (row.get("side") or "").strip().upper()
        order_id = (row.get("order_id") or "").strip()
        passed = (row.get("filter_passed") or "").strip() == "True"
        try:
            qty = float(row.get("quantity") or 0)
        except ValueError:
            qty = 0.0

        if not (passed and order_id and side in {"BUY", "SELL"} and qty > 0):
            skipped += 1
            continue

        price = row.get("price") or "0"
        try:
            portfolio.apply_fill(side.lower(), order_id, row["quantity"], price, fee=0)
            applied += 1
        except NegativeBalanceError as exc:
            print(
                f"ERROR: replay overdrew the ledger at CSV line {i} "
                f"({side} {qty} @ {price}, order {order_id}):\n  {exc}\n"
                f"The starting balances don't cover the historical fills — "
                f"supply a larger --start-usdt/--start-btc.\n"
                f"(Note: the shipped legacy run's executed rows are all SELLs, "
                f"so replaying from --start-btc 0 will always overdraw.)",
                file=sys.stderr,
            )
            sys.exit(1)

    return portfolio, applied, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild the Portfolio ledger from a legacy trades.csv"
    )
    parser.add_argument(
        "--csv", default="records/trades_legacy_pre_ledger.csv",
        help="Legacy 11-column trades CSV to replay",
    )
    parser.add_argument("--start-usdt", required=True, help="Starting USDT balance")
    parser.add_argument("--start-btc", default="0", help="Starting BTC balance")
    parser.add_argument(
        "--write", action="store_true",
        help="Persist the rebuilt ledger to --out (default: print only)",
    )
    parser.add_argument("--out", default="records/portfolio.json")
    parser.add_argument(
        "--force", action="store_true",
        help="Allow --write to overwrite an existing state file",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found", file=sys.stderr)
        sys.exit(1)

    portfolio, applied, skipped = replay(csv_path, args.start_usdt, args.start_btc)

    print(f"Replayed {csv_path}")
    print(f"  fills applied : {applied}")
    print(f"  rows skipped  : {skipped} (blocked/HOLD/no order_id)")
    print(f"  final USDT    : {portfolio.usdt}")
    print(f"  final BTC     : {portfolio.btc}")
    print("  (approximations: fee=0, decision price as fill price)")

    if args.write:
        out = Path(args.out)
        if out.exists() and not args.force:
            print(
                f"ERROR: {out} already exists — refusing to overwrite "
                f"(use --force to replace it)",
                file=sys.stderr,
            )
            sys.exit(1)
        portfolio.state_file = str(out)
        portfolio.save()
        print(f"  written to    : {out}")


if __name__ == "__main__":
    main()
