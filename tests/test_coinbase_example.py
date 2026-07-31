import asyncio
import json
from decimal import Decimal

from examples.coinbase_ticker import (
    LargeTradeSignal,
    MarketSpread,
    TradeNotional,
    flux,
    subscribe_message,
    ticker_from_message,
)

TICKER_MESSAGE = {
    "type": "ticker",
    "sequence": 37475248783,
    "product_id": "ETH-USD",
    "price": "1285.22",
    "open_24h": "1310.79",
    "volume_24h": "245532.79269678",
    "low_24h": "1280.52",
    "high_24h": "1313.8",
    "volume_30d": "9788783.60117027",
    "best_bid": "1285.04",
    "best_bid_size": "0.46688654",
    "best_ask": "1285.27",
    "best_ask_size": "1.56637040",
    "side": "buy",
    "time": "2022-10-19T23:28:22.061769Z",
    "trade_id": 370843401,
    "last_size": "11.4396987",
}

BTC_TICKER_MESSAGE = {
    **TICKER_MESSAGE,
    "product_id": "BTC-USD",
    "price": "100.00",
    "best_bid": "99.00",
    "best_ask": "101.00",
    "last_size": "2",
}

ETH_TICKER_MESSAGE = {
    **TICKER_MESSAGE,
    "product_id": "ETH-USD",
    "price": "10.00",
    "best_bid": "9.00",
    "best_ask": "11.00",
    "last_size": "3",
}


def test_subscribe_message_uses_coinbase_ticker_channel() -> None:
    message = json.loads(subscribe_message(["BTC-USD", "ETH-USD"]))

    assert message == {
        "type": "subscribe",
        "product_ids": ["BTC-USD", "ETH-USD"],
        "channels": ["ticker"],
    }


def test_ticker_from_message_ignores_non_ticker_messages() -> None:
    assert ticker_from_message({"type": "subscriptions"}) is None


def test_coinbase_ticker_example_processes_sample_payload() -> None:
    ticker = ticker_from_message(TICKER_MESSAGE)
    assert ticker is not None

    results = asyncio.run(flux.process_update(ticker))
    assert [type(result) for result in results] == [
        MarketSpread,
        TradeNotional,
        LargeTradeSignal,
    ]

    spread, notional, signal = results
    assert spread.spread == Decimal("0.23")
    assert spread.product_id == "ETH-USD"
    assert notional.notional == Decimal("14702.529563214")
    assert signal.active is False


def test_coinbase_ticker_example_keeps_product_caches_isolated() -> None:
    btc_ticker = ticker_from_message(BTC_TICKER_MESSAGE)
    eth_ticker = ticker_from_message(ETH_TICKER_MESSAGE)
    assert btc_ticker is not None
    assert eth_ticker is not None

    btc_results = asyncio.run(flux.process_update(btc_ticker))
    eth_results = asyncio.run(flux.process_update(eth_ticker))

    btc_notional = next(
        result for result in btc_results if isinstance(result, TradeNotional)
    )
    eth_notional = next(
        result for result in eth_results if isinstance(result, TradeNotional)
    )

    assert btc_notional.product_id == "BTC-USD"
    assert btc_notional.notional == Decimal("200.00")
    assert eth_notional.product_id == "ETH-USD"
    assert eth_notional.notional == Decimal("30.00")
