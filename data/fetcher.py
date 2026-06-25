"""Market data fetcher — Binance Testnet only.

`set_sandbox_mode(True)` is called unconditionally at construction; there
is no code path that connects to mainnet.
"""

import time
from typing import Optional

import ccxt
import pandas as pd
from loguru import logger


class BinanceDataFetcher:
    """Fetches OHLCV and account data from Binance Testnet via ccxt."""

    _MAX_RETRIES = 3
    _RETRY_DELAY = 2.0  # seconds base delay

    def __init__(self, api_key: str = "", secret: str = "") -> None:
        self._exchange = ccxt.binance(
            {
                "apiKey": api_key,
                "secret": secret,
                "options": {"defaultType": "spot"},
            }
        )
        # ALWAYS testnet — this cannot be bypassed from outside this module.
        self._exchange.set_sandbox_mode(True)
        logger.info("BinanceDataFetcher initialised (sandbox=True, testnet)")

    # ── Public API ────────────────────────────────────────────────────────

    def fetch_ohlcv(
        self, symbol: str, timeframe: str, limit: int = 100
    ) -> pd.DataFrame:
        """Return OHLCV DataFrame indexed by UTC timestamp."""
        raw = self._retry(self._exchange.fetch_ohlcv, symbol, timeframe, limit=limit)
        df = pd.DataFrame(
            raw, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        return df

    def fetch_ticker(self, symbol: str) -> dict:
        """Return current ticker dict for a symbol."""
        return self._retry(self._exchange.fetch_ticker, symbol)

    def fetch_balance(self) -> dict:
        """Return account balance dict keyed by currency."""
        return self._retry(self._exchange.fetch_balance)

    def get_market_filters(self, symbol: str) -> dict:
        """Best-effort lot-size / min-notional filters for a symbol.

        Returns a dict with the keys understood by core.portfolio.clip_quantity:
          amount_min  — minimum order quantity
          amount_step — quantity step (LOT_SIZE.stepSize)
          cost_min    — minimum notional (NOTIONAL.minNotional)

        Prefers Binance's authoritative raw filters and falls back to ccxt's
        normalized `limits`. Missing values are omitted. Returns {} if markets
        cannot load (e.g. no network) so callers fall back to no-clip with a
        logged note rather than crashing.
        """
        try:
            markets = self._exchange.load_markets()
            market = markets.get(symbol) or self._exchange.market(symbol)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Could not load market filters for {symbol}: {exc}")
            return {}

        filters: dict = {}
        try:
            limits = market.get("limits", {}) or {}
            amount_limits = limits.get("amount", {}) or {}
            cost_limits = limits.get("cost", {}) or {}
            if amount_limits.get("min") is not None:
                filters["amount_min"] = amount_limits["min"]
            if cost_limits.get("min") is not None:
                filters["cost_min"] = cost_limits["min"]

            # Authoritative raw Binance filters override the normalized values.
            raw_filters = (market.get("info", {}) or {}).get("filters", []) or []
            for f in raw_filters:
                ftype = f.get("filterType")
                if ftype == "LOT_SIZE" and f.get("stepSize") is not None:
                    filters["amount_step"] = f["stepSize"]
                elif ftype in {"MIN_NOTIONAL", "NOTIONAL"} and f.get("minNotional") is not None:
                    filters["cost_min"] = f["minNotional"]
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Error parsing market filters for {symbol}: {exc}")

        logger.debug(f"Market filters for {symbol}: {filters}")
        return filters

    # ── Internal helpers ──────────────────────────────────────────────────

    def _retry(self, fn, *args, **kwargs):
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                return fn(*args, **kwargs)
            except (ccxt.NetworkError, ccxt.RequestTimeout) as exc:
                last_exc = exc
                wait = self._RETRY_DELAY * attempt
                logger.warning(
                    f"Network error (attempt {attempt}/{self._MAX_RETRIES}): {exc}. "
                    f"Retrying in {wait:.0f}s…"
                )
                if attempt < self._MAX_RETRIES:
                    time.sleep(wait)
            except ccxt.RateLimitExceeded as exc:
                last_exc = exc
                wait = self._RETRY_DELAY * 5 * attempt
                logger.warning(f"Rate limit exceeded — waiting {wait:.0f}s")
                time.sleep(wait)
            except ccxt.BaseError as exc:
                # Non-transient errors (auth, bad symbol, …) — don't retry.
                logger.error(f"Exchange error (non-retryable): {exc}")
                raise
        raise last_exc  # type: ignore[misc]
