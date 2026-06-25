"""Tests for BinanceDataFetcher.get_market_filters (offline, stubbed exchange).

Constructing BinanceDataFetcher creates a ccxt client object but makes no
network call; we swap in a stub exchange so the parsing logic is tested without
hitting the API.
"""

from data.fetcher import BinanceDataFetcher


class _StubExchange:
    def __init__(self, market):
        self._market = market

    def load_markets(self):
        return {"BTC/USDT": self._market}

    def market(self, symbol):
        return self._market


def _fetcher_with(market):
    f = BinanceDataFetcher(api_key="", secret="")
    f._exchange = _StubExchange(market)
    return f


def test_filters_prefer_raw_binance_values():
    market = {
        "limits": {"amount": {"min": 0.0001}, "cost": {"min": 5.0}},
        "info": {
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.00001"},
                {"filterType": "NOTIONAL", "minNotional": "10.0"},
            ]
        },
    }
    filters = _fetcher_with(market).get_market_filters("BTC/USDT")
    assert filters["amount_min"] == 0.0001
    assert filters["amount_step"] == "0.00001"
    # Raw NOTIONAL.minNotional (10.0) overrides ccxt's normalized cost.min (5.0).
    assert filters["cost_min"] == "10.0"


def test_filters_fall_back_to_normalized_limits():
    market = {
        "limits": {"amount": {"min": 0.001}, "cost": {"min": 12.0}},
        "info": {"filters": []},  # no raw filters present
    }
    filters = _fetcher_with(market).get_market_filters("BTC/USDT")
    assert filters["amount_min"] == 0.001
    assert filters["cost_min"] == 12.0
    assert "amount_step" not in filters  # nothing to derive


def test_filters_empty_on_load_failure():
    f = BinanceDataFetcher(api_key="", secret="")

    class _Boom:
        def load_markets(self):
            raise RuntimeError("no network")

        def market(self, symbol):
            raise RuntimeError("no network")

    f._exchange = _Boom()
    assert f.get_market_filters("BTC/USDT") == {}
