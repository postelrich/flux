import asyncio
from datetime import datetime, timedelta, timezone
from inspect import isawaitable
from typing import Annotated

import pytest

from flux import AsyncFlux, CycleError, Flux, FluxModel, group_by, group_key, window

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Trade(FluxModel):
    symbol: str
    timestamp: datetime
    price: float
    quantity: float = 1


class High(FluxModel):
    symbol: str
    price: float | None
    count: int


class Display(FluxModel):
    symbol: str
    price: float | None


def trade(minute, price, symbol="A", quantity=1):
    return Trade(
        symbol=symbol,
        timestamp=START + timedelta(minutes=minute),
        price=price,
        quantity=quantity,
    )


def build(engine_type, *, size=None, duration=None):
    engine = engine_type(cache_key=lambda model: model.symbol)
    ref = window(
        Trade.price,
        by=Trade.symbol,
        size=size,
        duration=duration,
        order_by=Trade.timestamp if duration else None,
    )

    @engine.register
    def high(
        symbol: Annotated[str, group_key(Trade.symbol)],
        prices: Annotated[list[float], ref],
    ) -> High:
        return High(symbol=symbol, price=max(prices, default=None), count=len(prices))

    @engine.register
    def display(
        symbol: Annotated[str, High.symbol], price: Annotated[float | None, High.price]
    ) -> Display:
        return Display(symbol=symbol, price=price)

    return engine


async def resolve(result):
    return await result if isawaitable(result) else result


@pytest.mark.parametrize("engine_type", [Flux, AsyncFlux])
def test_count_windows_append_partition_and_bound_history(engine_type):
    async def scenario():
        engine = build(engine_type, size=2)
        for minute, price in enumerate([10, 30, 20, 5]):
            results = await resolve(engine.process_update(trade(minute, price)))
        assert results == [
            High(symbol="A", price=20, count=2),
            Display(symbol="A", price=20),
        ]
        await resolve(engine.process_update(trade(4, 99, "B")))
        state = next(iter(engine._windows.states.values()))
        assert {key: len(events) for key, events in state.groups.items()} == {
            "A": 2,
            "B": 1,
        }
        assert len(engine.model_cache[Trade]) == 2  # No unbounded cache per event.
        assert await resolve(engine.advance_time(START + timedelta(days=1))) == []
        assert await resolve(engine.remove(Trade, "A")) == [
            High(symbol="A", price=None, count=0),
            Display(symbol="A", price=None),
        ]
        assert "A" not in state.groups
        assert "B" in state.groups
        assert await resolve(engine.remove(Trade, "A")) == []

    asyncio.run(scenario())


@pytest.mark.parametrize("engine_type", [Flux, AsyncFlux])
def test_time_expiration_late_events_boundary_and_quiet_period(engine_type):
    async def scenario():
        engine = build(engine_type, duration=timedelta(minutes=5))
        await resolve(engine.process_update(trade(0, 100)))
        await resolve(engine.process_update(trade(4, 20)))
        # Late, but inside (watermark - duration, watermark].
        results = await resolve(engine.process_update(trade(2, 50)))
        assert results[0] == High(symbol="A", price=100, count=3)
        results = await resolve(engine.advance_time(START + timedelta(minutes=5)))
        assert results == [
            High(symbol="A", price=50, count=2),
            Display(symbol="A", price=50),
        ]
        assert await resolve(engine.process_update(trade(0, 999))) == []
        assert await resolve(engine.advance_time(START + timedelta(minutes=5))) == []
        results = await resolve(engine.advance_time(START + timedelta(minutes=9)))
        assert results == [
            High(symbol="A", price=None, count=0),
            Display(symbol="A", price=None),
        ]
        assert not next(iter(engine._windows.states.values())).groups
        assert (
            "A" in engine.model_cache[Trade]
        )  # Expiration doesn't delete latest rows.
        with pytest.raises(ValueError, match="backwards"):
            await resolve(engine.advance_time(START))

    asyncio.run(scenario())


def test_new_timestamp_expires_other_groups_and_keeps_windows_independent():
    engine = build(Flux, duration=timedelta(minutes=2))

    class Longer(FluxModel):
        symbol: str
        count: int

    @engine.register
    def longer(
        symbol: Annotated[str, group_key(Trade.symbol)],
        prices: Annotated[
            list[float],
            window(
                Trade.price,
                by=Trade.symbol,
                order_by=Trade.timestamp,
                duration=timedelta(minutes=10),
            ),
        ],
    ) -> Longer:
        return Longer(symbol=symbol, count=len(prices))

    engine.process_update(trade(0, 10))
    results = engine.process_update(trade(3, 20, "B"))
    assert High(symbol="A", price=None, count=0) in results
    assert High(symbol="B", price=20, count=1) in results
    assert engine.model_cache[Longer]["A"].count == 1
    assert Longer(symbol="A", count=0) in engine.advance_time(
        START + timedelta(minutes=10)
    )


def test_columns_align_in_event_time_order_and_equal_timestamps_keep_arrival_order():
    engine = Flux(cache_key=lambda model: model.symbol)
    seen = []

    @engine.register
    def collect(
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
    ) -> High:
        seen.append((prices, quantities))
        return High(symbol="A", price=None, count=len(prices))

    engine.process_update(trade(3, 30, quantity=3))
    engine.process_update(trade(1, 10, quantity=1))
    engine.process_update(trade(3, 31, quantity=4))
    assert seen[-1] == ([10, 30, 31], [1, 3, 4])
    assert len(engine._windows.states) == 1  # Aligned columns share history.


def test_invalid_event_is_rejected_before_latest_cache_changes():
    engine = build(Flux, duration=timedelta(minutes=5))
    valid = trade(0, 10)
    engine.process_update(valid)
    with pytest.raises(TypeError, match="timezone-aware"):
        engine.process_update(
            Trade(symbol="A", timestamp=datetime(2026, 1, 1), price=20)
        )
    assert engine.model_cache[Trade]["A"] is valid
    with pytest.raises(TypeError, match="timezone-aware"):
        engine.advance_time(datetime(2026, 1, 1))
    with pytest.raises(TypeError, match="timezone-aware"):
        engine.advance_time(None)


def test_async_window_function_and_removal():
    async def scenario():
        engine = AsyncFlux(cache_key=lambda model: model.symbol)

        @engine.register
        async def high(
            prices: Annotated[
                list[float], window(Trade.price, by=Trade.symbol, size=2)
            ],
        ) -> High:
            await asyncio.sleep(0)
            return High(symbol="A", price=max(prices, default=None), count=len(prices))

        assert await engine.process_update(trade(0, 4)) == [
            High(symbol="A", price=4, count=1)
        ]
        assert await engine.remove(Trade, "A") == [
            High(symbol="A", price=None, count=0)
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"size": 0},
        {"size": True},
        {"size": 1.5},
        {"size": 2, "duration": timedelta(minutes=1)},
        {"duration": timedelta(0), "order_by": Trade.timestamp},
        {"duration": timedelta(minutes=1)},
        {"size": 2, "order_by": Trade.timestamp},
    ],
)
def test_invalid_window_specs(kwargs):
    with pytest.raises(ValueError):
        window(Trade.price, by=Trade.symbol, **kwargs)


def test_registration_rejects_mixed_windows_and_cycles():
    engine = Flux()

    def mixed(
        prices: Annotated[list[float], window(Trade.price, by=Trade.symbol, size=2)],
        quantities: Annotated[
            list[float], window(Trade.quantity, by=Trade.symbol, size=3)
        ],
    ) -> High: ...

    def grouped(
        prices: Annotated[list[float], window(Trade.price, by=Trade.symbol, size=2)],
        quantities: Annotated[list[float], group_by(Trade.quantity, by=Trade.symbol)],
    ) -> High: ...

    def cycle(
        prices: Annotated[list[float], window(Trade.price, by=Trade.symbol, size=2)],
    ) -> Trade: ...

    for func in (mixed, grouped):
        with pytest.raises(TypeError, match="same window"):
            engine.register(func)
    with pytest.raises(CycleError):
        engine.register(cycle)
    assert not engine._windows.states
    assert not engine.graph.nodes


def test_mutable_values_are_snapshotted_and_not_changed_by_consumers():
    class Payload(FluxModel):
        symbol: str
        values: list[int]

    engine = Flux(cache_key=lambda model: model.symbol)
    seen = []

    @engine.register
    def collect(
        values: Annotated[
            list[list[int]], window(Payload.values, by=Payload.symbol, size=2)
        ],
    ) -> High:
        seen.append([list(value) for value in values])
        values[0].append(999)
        return High(symbol="A", price=None, count=len(values))

    original = Payload(symbol="A", values=[1])
    engine.process_update(original)
    original.values.append(2)
    engine.process_update(Payload(symbol="A", values=[3]))
    assert seen == [[[1]], [[1], [3]]]


def test_window_registration_does_not_silently_backfill_latest_cache():
    engine = Flux(cache_key=lambda model: model.symbol)
    engine.process_update(trade(0, 10))

    def high(
        prices: Annotated[list[float], window(Trade.price, by=Trade.symbol, size=2)],
    ) -> High:
        return High(symbol="A", price=max(prices, default=None), count=len(prices))

    with pytest.raises(ValueError, match="before processing"):
        engine.register(high)
    assert not engine._windows.states
    assert not engine.graph.nodes


def test_reused_cache_key_preserves_event_groups_until_explicit_removal():
    engine = Flux(
        cache_key=lambda model: 1 if isinstance(model, Trade) else model.symbol
    )

    @engine.register
    def high(
        symbol: Annotated[str, group_key(Trade.symbol)],
        prices: Annotated[list[float], window(Trade.price, by=Trade.symbol, size=2)],
    ) -> High:
        return High(symbol=symbol, price=max(prices, default=None), count=len(prices))

    engine.process_update(trade(0, 10, "A"))
    engine.process_update(trade(1, 20, "B"))
    assert engine.model_cache[High]["A"].price == 10
    results = engine.remove(Trade, 1)
    assert {result.symbol: result.count for result in results} == {"A": 0, "B": 0}
    assert not next(iter(engine._windows.states.values())).groups
