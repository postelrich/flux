"""Aggregate latest positions by account, including moves and removals."""

from __future__ import annotations

from typing import Annotated

from flux import Flux, FluxModel, group_by, group_key


class Position(FluxModel):
    position_id: int
    account_id: str
    quantity: float
    price: float


class AccountTotal(FluxModel):
    account_id: str
    value: float
    positions: int


def cache_key(model: FluxModel) -> int | str:
    # Row identity must stay the same when the row moves to another group.
    if isinstance(model, Position):
        return model.position_id
    return model.account_id


def build_engine() -> Flux:
    engine = Flux(cache_key=cache_key)

    @engine.register
    def account_total(
        account_id: Annotated[str, group_key(Position.account_id)],
        quantities: Annotated[
            list[float], group_by(Position.quantity, by=Position.account_id)
        ],
        prices: Annotated[
            list[float], group_by(Position.price, by=Position.account_id)
        ],
    ) -> AccountTotal:
        # Both lists follow the same member order. For a NumPy/Numba kernel,
        # convert them with np.asarray(values, dtype=np.float64) here.
        return AccountTotal(
            account_id=account_id,
            value=sum(q * p for q, p in zip(quantities, prices, strict=True)),
            positions=len(prices),
        )

    return engine


def main() -> None:
    engine = build_engine()
    updates = [
        Position(position_id=1, account_id="A", quantity=2, price=10),
        Position(position_id=2, account_id="A", quantity=3, price=20),
        Position(position_id=1, account_id="A", quantity=2, price=15),
        Position(position_id=1, account_id="B", quantity=2, price=15),
    ]
    for update in updates:
        print(f"Update position {update.position_id} in account {update.account_id}")
        for result in sorted(engine.process_update(update), key=lambda r: r.account_id):
            print(f"  {result}")
    print("Remove position 2 (account A becomes empty)")
    for result in engine.remove(Position, 2):
        print(f"  {result}")


if __name__ == "__main__":
    main()
