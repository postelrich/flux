import asyncio
from inspect import isawaitable
from typing import Annotated

import pytest

from flux import AsyncFlux, CycleError, Flux, FluxModel, group_by, group_key, join


class Position(FluxModel):
    id: int
    account: str | None
    quantity: float
    price: float


class Total(FluxModel):
    account: str | None
    value: float
    count: int


class Display(FluxModel):
    account: str | None
    value: float


def row_key(model):
    return model.id if isinstance(model, Position) else model.account


def register_total(engine):
    @engine.register
    def total(
        account: Annotated[str | None, group_key(Position.account)],
        quantities: Annotated[
            list[float], group_by(Position.quantity, by=Position.account)
        ],
        prices: Annotated[list[float], group_by(Position.price, by=Position.account)],
    ) -> Total:
        return Total(
            account=account,
            value=sum(q * p for q, p in zip(quantities, prices, strict=True)),
            count=len(prices),
        )

    @engine.register
    def display(
        account: Annotated[str | None, Total.account],
        value: Annotated[float, Total.value],
    ) -> Display:
        return Display(account=account, value=value)


async def resolve(result):
    return await result if isawaitable(result) else result


@pytest.mark.parametrize("engine_type", [Flux, AsyncFlux])
def test_insert_replace_move_remove_and_downstream(engine_type):
    async def scenario():
        engine = engine_type(cache_key=row_key)
        register_total(engine)
        await resolve(
            engine.process_update(Position(id=1, account="A", quantity=2, price=10))
        )
        results = await resolve(
            engine.process_update(Position(id=2, account="A", quantity=3, price=7))
        )
        assert results == [
            Total(account="A", value=41, count=2),
            Display(account="A", value=41),
        ]
        results = await resolve(
            engine.process_update(Position(id=1, account="A", quantity=4, price=5))
        )
        assert results[0] == Total(account="A", value=41, count=2)
        # Moving a row invalidates both groups, without duplicating membership.
        results = await resolve(
            engine.process_update(Position(id=1, account="B", quantity=4, price=6))
        )
        totals = {r.account: r for r in results if isinstance(r, Total)}
        assert totals == {
            "A": Total(account="A", value=21, count=1),
            "B": Total(account="B", value=24, count=1),
        }
        assert {r.account: r.value for r in results if isinstance(r, Display)} == {
            "A": 21,
            "B": 24,
        }
        assert await resolve(engine.remove(Position, 2)) == [
            Total(account="A", value=0, count=0),
            Display(account="A", value=0),
        ]
        assert await resolve(engine.remove(Position, 2)) == []
        # Moving the last member also emits an empty result for its old group.
        results = await resolve(
            engine.process_update(Position(id=1, account=None, quantity=1, price=9))
        )
        assert {r.account: r.value for r in results if isinstance(r, Total)} == {
            "B": 0,
            None: 9,
        }
        assert engine.field_index[Position.account] == {None: {1}}

    asyncio.run(scenario())


def test_stable_aligned_order_with_incomparable_keys_and_reinsertion():
    engine = Flux(
        cache_key=lambda model: (
            (model.id if model.id == 10 else ("position", model.id))
            if isinstance(model, Position)
            else model.account
        )
    )
    seen = []

    @engine.register
    def collect(
        quantities: Annotated[
            list[float], group_by(Position.quantity, by=Position.account)
        ],
        prices: Annotated[list[float], group_by(Position.price, by=Position.account)],
    ) -> Total:
        seen.append((quantities, prices))
        return Total(account="A", value=0, count=len(prices))

    engine.process_update(Position(id=10, account="A", quantity=1, price=10))
    engine.process_update(Position(id=2, account="A", quantity=2, price=20))
    engine.process_update(Position(id=10, account="A", quantity=3, price=30))
    assert seen[-1] == ([3, 2], [30, 20])
    assert seen[0] == ([1], [10])  # Previous lists are snapshots.
    engine.remove(Position, 10)
    engine.process_update(Position(id=10, account="A", quantity=4, price=40))
    assert seen[-1] == ([2, 4], [20, 40])


def test_async_group_function_is_awaited():
    async def scenario():
        engine = AsyncFlux(cache_key=row_key)

        @engine.register
        async def total(
            account: Annotated[str | None, group_key(Position.account)],
            prices: Annotated[
                list[float], group_by(Position.price, by=Position.account)
            ],
        ) -> Total:
            await asyncio.sleep(0)
            return Total(account=account, value=sum(prices), count=len(prices))

        assert await engine.process_update(
            Position(id=1, account="A", quantity=1, price=5)
        ) == [Total(account="A", value=5, count=1)]
        assert await engine.remove(Position, 1) == [
            Total(account="A", value=0, count=0)
        ]

    asyncio.run(scenario())


class Quote(FluxModel):
    symbol: str
    price: float


class Holding(FluxModel):
    id: int
    account: str
    symbol: str
    quantity: float


@pytest.mark.parametrize("engine_type", [Flux, AsyncFlux])
def test_join_fanout_finishes_before_group_aggregation(engine_type):
    async def scenario():
        def key(model):
            if isinstance(model, Quote):
                return model.symbol
            if isinstance(model, Holding | Position):
                return model.id
            return model.account

        engine = engine_type(cache_key=key)

        @engine.register
        def mark(
            id: Annotated[int, Holding.id],
            account: Annotated[str, Holding.account],
            quantity: Annotated[float, Holding.quantity],
            price: Annotated[
                float, join(Quote.price, left=Holding.symbol, right=Quote.symbol)
            ],
        ) -> Position:
            return Position(id=id, account=account, quantity=quantity, price=price)

        register_total(engine)
        await resolve(engine.process_update(Quote(symbol="X", price=10)))
        for id in (1, 2):
            await resolve(
                engine.process_update(
                    Holding(id=id, account="A", symbol="X", quantity=id)
                )
            )
        results = await resolve(engine.process_update(Quote(symbol="X", price=20)))
        assert [r for r in results if isinstance(r, Total)] == [
            Total(account="A", value=60, count=2)
        ]
        assert results[-1] == Display(account="A", value=60)

    asyncio.run(scenario())


def test_invalid_group_declarations_and_cycles():
    with pytest.raises(TypeError, match="same model"):
        group_by(Position.price, by=Total.account)
    with pytest.raises(TypeError, match="field reference"):
        group_key("account")

    def no_collection(
        account: Annotated[str, group_key(Position.account)],
    ) -> Total: ...

    def mixed(
        prices: Annotated[list[float], group_by(Position.price, by=Position.account)],
        account: Annotated[str, Position.account],
    ) -> Total: ...

    def different_groups(
        prices: Annotated[list[float], group_by(Position.price, by=Position.account)],
        account: Annotated[int, group_key(Position.id)],
    ) -> Total: ...

    def cycle(
        prices: Annotated[list[float], group_by(Position.price, by=Position.account)],
    ) -> Position: ...

    engine = Flux(cache_key=row_key)
    for func, message in [
        (no_collection, "at least one"),
        (mixed, "cannot mix"),
        (different_groups, "same by"),
    ]:
        with pytest.raises(TypeError, match=message):
            engine.register(func)
    with pytest.raises(CycleError):
        engine.register(cycle)
    assert not engine.graph.nodes


class UnhashableGroup(FluxModel):
    id: int
    account: list[str]
    price: float


def test_unhashable_group_rejected_before_cache_mutation():
    engine = Flux(cache_key=lambda model: model.id)

    @engine.register
    def total(
        prices: Annotated[
            list[float], group_by(UnhashableGroup.price, by=UnhashableGroup.account)
        ],
    ) -> Total:
        return Total(account="A", value=sum(prices), count=len(prices))

    with pytest.raises(TypeError, match="hashable"):
        engine.process_update(UnhashableGroup(id=1, account=["A"], price=1))
    assert not engine.model_cache[UnhashableGroup]
