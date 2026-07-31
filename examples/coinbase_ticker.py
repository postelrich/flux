from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

import websockets
from pydantic import ConfigDict

from flux import AsyncFlux, FluxModel

COINBASE_WS_URL = "wss://ws-feed.exchange.coinbase.com"
LARGE_TRADE_THRESHOLD = Decimal("100000")


class CoinbaseTicker(FluxModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["ticker"]
    product_id: str
    price: Decimal
    open_24h: Decimal
    volume_24h: Decimal
    low_24h: Decimal
    high_24h: Decimal
    volume_30d: Decimal
    best_bid: Decimal
    best_bid_size: Decimal
    best_ask: Decimal
    best_ask_size: Decimal
    side: Literal["buy", "sell"]
    time: datetime
    trade_id: int
    last_size: Decimal


class MarketSpread(FluxModel):
    product_id: str
    mid_price: Decimal
    spread: Decimal
    spread_bps: Decimal


class TradeNotional(FluxModel):
    product_id: str
    side: str
    price: Decimal
    size: Decimal
    notional: Decimal
    time: datetime


class LargeTradeSignal(FluxModel):
    product_id: str
    notional: Decimal
    threshold: Decimal
    active: bool


def model_product_id(model: FluxModel) -> str:
    return str(model.product_id)


flux = AsyncFlux(cache_key=model_product_id)


@flux.register
def calculate_spread(
    product_id: Annotated[str, CoinbaseTicker.f.product_id],
    price: Annotated[Decimal, CoinbaseTicker.f.price],
    best_bid: Annotated[Decimal, CoinbaseTicker.f.best_bid],
    best_ask: Annotated[Decimal, CoinbaseTicker.f.best_ask],
) -> MarketSpread:
    spread = best_ask - best_bid
    return MarketSpread(
        product_id=product_id,
        mid_price=(best_bid + best_ask) / Decimal("2"),
        spread=spread,
        spread_bps=(spread / price) * Decimal("10000"),
    )


@flux.register
def calculate_trade_notional(
    product_id: Annotated[str, CoinbaseTicker.f.product_id],
    side: Annotated[str, CoinbaseTicker.f.side],
    price: Annotated[Decimal, CoinbaseTicker.f.price],
    last_size: Annotated[Decimal, CoinbaseTicker.f.last_size],
    time: Annotated[datetime, CoinbaseTicker.f.time],
) -> TradeNotional:
    return TradeNotional(
        product_id=product_id,
        side=side,
        price=price,
        size=last_size,
        notional=price * last_size,
        time=time,
    )


@flux.register
def flag_large_trade(
    product_id: Annotated[str, TradeNotional.f.product_id],
    notional: Annotated[Decimal, TradeNotional.f.notional],
) -> LargeTradeSignal:
    return LargeTradeSignal(
        product_id=product_id,
        notional=notional,
        threshold=LARGE_TRADE_THRESHOLD,
        active=notional >= LARGE_TRADE_THRESHOLD,
    )


def ticker_from_message(message: dict[str, object]) -> CoinbaseTicker | None:
    if message.get("type") != "ticker":
        return None
    return CoinbaseTicker.model_validate(message)


def subscribe_message(product_ids: list[str]) -> str:
    return json.dumps(
        {
            "type": "subscribe",
            "product_ids": product_ids,
            "channels": ["ticker"],
        }
    )


def format_result(result: FluxModel) -> str | None:
    if isinstance(result, MarketSpread):
        return (
            f"{result.product_id} spread={result.spread:.2f} "
            f"({result.spread_bps:.2f} bps) mid={result.mid_price:.2f}"
        )

    if isinstance(result, TradeNotional):
        return (
            f"{result.product_id} {result.side} "
            f"size={result.size:f} price={result.price:.2f} "
            f"notional={result.notional:.2f}"
        )

    if isinstance(result, LargeTradeSignal) and result.active:
        return (
            f"{result.product_id} large trade "
            f"notional={result.notional:.2f} threshold={result.threshold:.2f}"
        )

    return None


async def stream_tickers(product_ids: list[str], max_tickers: int | None) -> None:
    count = 0

    async with websockets.connect(COINBASE_WS_URL, ping_interval=None) as websocket:
        await websocket.send(subscribe_message(product_ids))

        async for raw_message in websocket:
            message = json.loads(raw_message)
            ticker = ticker_from_message(message)
            if ticker is None:
                continue

            for result in await flux.process_update(ticker):
                output = format_result(result)
                if output is not None:
                    print(output)

            count += 1
            if max_tickers is not None and count >= max_tickers:
                break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream Coinbase ticker data through AsyncFlux."
    )
    parser.add_argument(
        "product_ids",
        nargs="*",
        default=["BTC-USD"],
        help="Coinbase product ids to subscribe to.",
    )
    parser.add_argument(
        "--max-tickers",
        type=int,
        default=10,
        help="Stop after this many ticker messages. Use 0 to run until interrupted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_tickers = args.max_tickers or None
    asyncio.run(stream_tickers(args.product_ids, max_tickers))


if __name__ == "__main__":
    main()
