"""Rolling highs and volume-weighted prices over a simulated event stream."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated

from flux import Flux, FluxModel, group_key, window


class Trade(FluxModel):
    symbol: str
    timestamp: datetime
    price: float
    quantity: float


class RollingStats(FluxModel):
    symbol: str
    high: float | None
    vwap: float | None
    trades: int


class RecentHigh(FluxModel):
    symbol: str
    high: float | None


def build_engine() -> Flux:
    # Only the latest trade per symbol is kept in the ordinary cache.
    # Window history independently retains the fields needed by each function.
    engine = Flux(cache_key=lambda model: model.symbol)

    @engine.register
    def rolling_stats(
        symbol: Annotated[str, group_key(Trade.symbol)],
        prices: Annotated[
            list[float],
            window(
                Trade.price,
                by=Trade.symbol,
                order_by=Trade.timestamp,
                duration=timedelta(minutes=5),
            ),
        ],
        quantities: Annotated[
            list[float],
            window(
                Trade.quantity,
                by=Trade.symbol,
                order_by=Trade.timestamp,
                duration=timedelta(minutes=5),
            ),
        ],
    ) -> RollingStats:
        volume = sum(quantities)
        return RollingStats(
            symbol=symbol,
            high=max(prices, default=None),
            vwap=(
                sum(p * q for p, q in zip(prices, quantities, strict=True)) / volume
                if volume
                else None
            ),
            trades=len(prices),
        )

    @engine.register
    def recent_high(
        symbol: Annotated[str, group_key(Trade.symbol)],
        prices: Annotated[list[float], window(Trade.price, by=Trade.symbol, size=3)],
    ) -> RecentHigh:
        return RecentHigh(symbol=symbol, high=max(prices, default=None))

    return engine


def main() -> None:
    engine = build_engine()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for minute, price, quantity in [(0, 100, 2), (4, 90, 1), (2, 95, 3), (6, 80, 1)]:
        print(f"Trade at +{minute}m: price={price}, quantity={quantity}")
        for result in engine.process_update(
            Trade(
                symbol="ABC",
                timestamp=start + timedelta(minutes=minute),
                price=price,
                quantity=quantity,
            )
        ):
            print(f"  {result}")
    # No new trades: explicitly advance event time to expire the time window.
    print("Advance to +11m (count window is unchanged)")
    for result in engine.advance_time(start + timedelta(minutes=11)):
        print(f"  {result}")


if __name__ == "__main__":
    main()
