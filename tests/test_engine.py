import asyncio
from typing import Annotated

import pytest

from flux import AsyncFlux, CycleError, Flux, FluxModel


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
