import asyncio
from typing import Annotated

import pytest

from flux import AsyncFlux, CycleError, Flux, FluxModel, join


def test_process_update_triggers_downstream_function() -> None:
    class Result(FluxModel):
        y: int

    class Incremented(FluxModel):
        value: int

    flux = Flux()

    @flux.register
    def increment(y: Annotated[int, Result.f.y]) -> Incremented:
        return Incremented(value=y + 1)

    assert flux.process_update(Result(y=1)) == [Incremented(value=2)]


def test_multi_model_inputs_wait_until_all_values_are_cached() -> None:
    class A(FluxModel):
        y: int

    class B(FluxModel):
        y: int

    class Combined(FluxModel):
        total: int

    flux = Flux()

    @flux.register
    def combine(a_y: Annotated[int, A.f.y], b_y: Annotated[int, B.f.y]) -> Combined:
        return Combined(total=a_y + b_y)

    assert flux.process_update(A(y=2)) == []
    assert flux.process_update(B(y=3)) == [Combined(total=5)]


def test_cache_key_keeps_multi_input_streams_isolated() -> None:
    class Price(FluxModel):
        symbol: str
        value: int

    class Size(FluxModel):
        symbol: str
        value: int

    class Notional(FluxModel):
        symbol: str
        value: int

    flux = Flux(cache_key=lambda model: model.symbol)

    @flux.register
    def notional(
        symbol: Annotated[str, Price.f.symbol],
        price: Annotated[int, Price.f.value],
        size: Annotated[int, Size.f.value],
    ) -> Notional:
        return Notional(symbol=symbol, value=price * size)

    assert flux.process_update(Price(symbol="BTC-USD", value=100)) == []
    assert flux.process_update(Size(symbol="ETH-USD", value=3)) == []
    assert flux.process_update(Size(symbol="BTC-USD", value=2)) == [
        Notional(symbol="BTC-USD", value=200)
    ]


def test_unkeyed_cache_uses_latest_values_across_streams() -> None:
    class Price(FluxModel):
        symbol: str
        value: int

    class Size(FluxModel):
        symbol: str
        value: int

    class Notional(FluxModel):
        symbol: str
        value: int

    flux = Flux()

    @flux.register
    def notional(
        symbol: Annotated[str, Price.f.symbol],
        price: Annotated[int, Price.f.value],
        size: Annotated[int, Size.f.value],
    ) -> Notional:
        return Notional(symbol=symbol, value=price * size)

    assert flux.process_update(Price(symbol="BTC-USD", value=100)) == []
    assert flux.process_update(Size(symbol="ETH-USD", value=3)) == [
        Notional(symbol="BTC-USD", value=300)
    ]


def test_join_recalculates_anchor_on_either_side_of_streaming_join() -> None:
    class OptionQuote(FluxModel):
        option_symbol: str
        underlying_symbol: str
        option_price: int

    class UnderlyingQuote(FluxModel):
        symbol: str
        underlying_price: int

    class Greeks(FluxModel):
        option_symbol: str
        underlying_symbol: str
        intrinsic: int

    def row_key(model: FluxModel) -> str:
        if isinstance(model, OptionQuote | Greeks):
            return model.option_symbol
        if isinstance(model, UnderlyingQuote):
            return model.symbol
        raise TypeError(f"unsupported model: {type(model).__name__}")

    flux = Flux(cache_key=row_key)

    @flux.register(anchor=OptionQuote)
    def calculate_greeks(
        option_symbol: Annotated[str, OptionQuote.f.option_symbol],
        underlying_symbol: Annotated[str, OptionQuote.f.underlying_symbol],
        option_price: Annotated[int, OptionQuote.f.option_price],
        underlying_price: Annotated[
            int,
            join(
                UnderlyingQuote.f.underlying_price,
                left=OptionQuote.f.underlying_symbol,
                right=UnderlyingQuote.f.symbol,
            ),
        ],
    ) -> Greeks:
        return Greeks(
            option_symbol=option_symbol,
            underlying_symbol=underlying_symbol,
            intrinsic=underlying_price - option_price,
        )

    assert (
        flux.process_update(UnderlyingQuote(symbol="AAPL", underlying_price=100)) == []
    )
    assert flux.process_update(
        OptionQuote(
            option_symbol="AAPL-100C",
            underlying_symbol="AAPL",
            option_price=5,
        )
    ) == [Greeks(option_symbol="AAPL-100C", underlying_symbol="AAPL", intrinsic=95)]
    assert flux.process_update(
        OptionQuote(
            option_symbol="AAPL-110C",
            underlying_symbol="AAPL",
            option_price=2,
        )
    ) == [Greeks(option_symbol="AAPL-110C", underlying_symbol="AAPL", intrinsic=98)]

    results = flux.process_update(UnderlyingQuote(symbol="AAPL", underlying_price=101))

    assert sorted(results, key=lambda result: result.option_symbol) == [
        Greeks(option_symbol="AAPL-100C", underlying_symbol="AAPL", intrinsic=96),
        Greeks(option_symbol="AAPL-110C", underlying_symbol="AAPL", intrinsic=99),
    ]
    assert (
        flux.process_update(UnderlyingQuote(symbol="MSFT", underlying_price=50)) == []
    )


def test_register_rejects_plain_argument_annotations() -> None:
    class Result(FluxModel):
        y: int

    flux = Flux()

    with pytest.raises(TypeError, match="must be annotated"):

        @flux.register
        def invalid(y: int) -> Result:
            return Result(y=y)


def test_register_requires_pydantic_model_return_type() -> None:
    class Result(FluxModel):
        y: int

    flux = Flux()

    with pytest.raises(TypeError, match="must return a Pydantic model"):

        @flux.register
        def invalid(y: Annotated[int, Result.f.y]) -> int:
            return y


def test_register_rejects_direct_dependency_cycle() -> None:
    class Result(FluxModel):
        y: int

    flux = Flux()

    with pytest.raises(CycleError, match="depends on itself"):

        @flux.register
        def invalid(y: Annotated[int, Result.f.y]) -> Result:
            return Result(y=y)


def test_register_rejects_indirect_dependency_cycle() -> None:
    class A(FluxModel):
        x: int

    class B(FluxModel):
        y: int

    flux = Flux()

    @flux.register
    def a_to_b(x: Annotated[int, A.f.x]) -> B:
        return B(y=x + 1)

    with pytest.raises(CycleError, match="dependency cycle"):

        @flux.register
        def b_to_a(y: Annotated[int, B.f.y]) -> A:
            return A(x=y + 1)


def test_async_flux_process_update_awaits_downstream_function() -> None:
    class Result(FluxModel):
        y: int

    class Incremented(FluxModel):
        value: int

    async def scenario() -> None:
        flux = AsyncFlux()

        @flux.register
        async def increment(y: Annotated[int, Result.f.y]) -> Incremented:
            await asyncio.sleep(0)
            return Incremented(value=y + 1)

        assert await flux.process_update(Result(y=1)) == [Incremented(value=2)]

    asyncio.run(scenario())


def test_async_flux_waits_for_multi_model_inputs_across_updates() -> None:
    class A(FluxModel):
        y: int

    class B(FluxModel):
        y: int

    class Combined(FluxModel):
        total: int

    async def scenario() -> None:
        flux = AsyncFlux()

        @flux.register
        async def combine(
            a_y: Annotated[int, A.f.y],
            b_y: Annotated[int, B.f.y],
        ) -> Combined:
            await asyncio.sleep(0)
            return Combined(total=a_y + b_y)

        assert await flux.process_update(A(y=2)) == []
        assert await flux.process_update(B(y=3)) == [Combined(total=5)]

    asyncio.run(scenario())


def test_async_flux_accepts_sync_downstream_function() -> None:
    class Result(FluxModel):
        y: int

    class Incremented(FluxModel):
        value: int

    async def scenario() -> None:
        flux = AsyncFlux()

        @flux.register
        def increment(y: Annotated[int, Result.f.y]) -> Incremented:
            return Incremented(value=y + 1)

        assert await flux.process_update(Result(y=1)) == [Incremented(value=2)]

    asyncio.run(scenario())


def test_sync_flux_rejects_async_downstream_function() -> None:
    class Result(FluxModel):
        y: int

    class Incremented(FluxModel):
        value: int

    flux = Flux()

    @flux.register
    async def increment(y: Annotated[int, Result.f.y]) -> Incremented:
        return Incremented(value=y + 1)

    with pytest.raises(TypeError, match="use AsyncFlux"):
        flux.process_update(Result(y=1))
