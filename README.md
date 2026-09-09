# Flux Engine

Flux Engine is a small Pydantic-based calculation engine. Functions declare
dependencies on Pydantic model fields with `typing.Annotated`, and Flux runs
registered downstream functions when their required inputs are available.
Registration rejects dependency cycles, so the calculation graph remains a DAG.

Reference fields directly on model classes: `Annotated[float, Price.value]`.
`Price.value` is a dependency reference, while `price.value` on an instance is
the actual value. The older `Price.f.value` syntax remains supported, including
as a fallback for fields whose names collide with existing class attributes.
Use `Annotated` to preserve the parameter's type for editors and type checkers.

## Example

```python
from typing import Annotated

from flux import Flux, FluxModel


class Result(FluxModel):
    y: int


class Incremented(FluxModel):
    value: int


flux = Flux()


@flux.register
def bar(y: Annotated[int, Result.y]) -> Incremented:
    return Incremented(value=y + 1)


print(flux.process_update(Result(y=1)))
```

Output:

```text
[Incremented(value=2)]
```

## Async Example

Use `AsyncFlux` when registered functions are async. The registration API is
the same, but `process_update` is awaited.

```python
import asyncio
from typing import Annotated

from flux import AsyncFlux, FluxModel


class Result(FluxModel):
    y: int


class Incremented(FluxModel):
    value: int


flux = AsyncFlux()


@flux.register
async def bar(y: Annotated[int, Result.y]) -> Incremented:
    await asyncio.sleep(0)
    return Incremented(value=y + 1)


async def main() -> None:
    print(await flux.process_update(Result(y=1)))


asyncio.run(main())
```

## NumPy / Numba Batch Example

Run a portfolio batch through two registered functions: NumPy calculates each
position's P&L, then a Numba-compiled kernel totals the gains and losses.

```bash
python -m pip install -e '.[examples]'
python examples/batch_numpy_numba.py
```

The example produces position P&Ls of `[100., -25., -40.]` and a total P&L of
`35.0`. One update contains the entire batch as aligned, one-dimensional
`float64` arrays; Flux does not automatically batch separate row updates.
Portfolio IDs isolate cached batches. Submit a new batch through
`process_update` to recalculate; in-place array changes do not trigger Flux.
Numba compiles its numerical kernel on the first call, adding startup latency.

## Streaming NumPy / Numba Example

The more involved streaming example simulates individual quotes for four symbols
and values two portfolios, including short positions:

```bash
python -m pip install -e '.[examples]'
python examples/streaming_numpy_numba.py --ticks 40 --batch-size 5 --interval 0.1
```

Every five ticks, an application-side batcher emits a fresh price snapshot for
each portfolio. Three registered functions form a chain:

1. NumPy computes position P&Ls and signed exposures.
2. A Numba kernel computes total P&L, gross/net exposure, and concentration.
3. A limit check emits an `OK` or `ALERT` status for each portfolio snapshot.

The illustrative limits flag a loss above 50 or a single position above 60% of
gross exposure. The long-short portfolio starts above the concentration limit,
so both statuses appear without waiting for a large price move.

The feed is deterministic with `--seed 7`, requires no network, and flushes a
final partial batch. Latest prices start from the simulated opening prices;
repeated quotes within a batch replace the previous price. This is a count-based
batch of latest values, not an event history or time window. Array columns follow
one fixed symbol order and snapshots own their arrays. Storage stays bounded by
the four symbols and two portfolios.

`AsyncFlux` processes snapshots sequentially, letting the consumer pace this
simulated feed. CPU calculations run inline, with the Numba kernel warmed before
streaming starts. A live feed would need its own buffering/backpressure policy.
Use `--interval 0` for a quick run.

## Streaming Joins

Use `join(...)` with an anchor model when a function needs to combine streams
that have different keys. For example, option Greeks can be anchored on an
option quote and join to the latest underlying quote:

```python
@flux.register(anchor=OptionQuote)
def calculate_greeks(
    option_symbol: Annotated[str, OptionQuote.option_symbol],
    option_price: Annotated[Decimal, OptionQuote.price],
    underlying_price: Annotated[
        Decimal,
        join(
            UnderlyingQuote.price,
            left=OptionQuote.underlying_symbol,
            right=UnderlyingQuote.symbol,
        ),
    ],
) -> Greeks:
    ...
```

When an `OptionQuote` updates, Flux recalculates that option. When an
`UnderlyingQuote` updates, Flux recalculates every cached option whose
`underlying_symbol` matches the underlying quote's `symbol`.

## Development

Run the live Coinbase ticker example with:

```bash
python examples/coinbase_ticker.py BTC-USD ETH-USD --max-tickers 10
```

The example uses Coinbase Exchange's public WebSocket ticker feed and does not
require API credentials. It configures Flux with `cache_key=lambda model:
model.product_id`, so cached values for `BTC-USD` and `ETH-USD` stay isolated.

Run the tests with:

```bash
python -m pytest
```

Install pre-commit hooks with:

```bash
pre-commit install
```

Run all hooks manually with:

```bash
pre-commit run --all-files
```
