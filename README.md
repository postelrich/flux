# Flux Engine

Flux Engine is a small Pydantic-based calculation engine. Functions declare
dependencies on Pydantic model fields with `typing.Annotated`, and Flux runs
registered downstream functions when their required inputs are available.
Registration rejects dependency cycles, so the calculation graph remains a DAG.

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
def bar(y: Annotated[int, Result.f.y]) -> Incremented:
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
async def bar(y: Annotated[int, Result.f.y]) -> Incremented:
    await asyncio.sleep(0)
    return Incremented(value=y + 1)


async def main() -> None:
    print(await flux.process_update(Result(y=1)))


asyncio.run(main())
```

## Streaming Joins

Use `join(...)` with an anchor model when a function needs to combine streams
that have different keys. For example, option Greeks can be anchored on an
option quote and join to the latest underlying quote:

```python
@flux.register(anchor=OptionQuote)
def calculate_greeks(
    option_symbol: Annotated[str, OptionQuote.f.option_symbol],
    option_price: Annotated[Decimal, OptionQuote.f.price],
    underlying_price: Annotated[
        Decimal,
        join(
            UnderlyingQuote.f.price,
            left=OptionQuote.f.underlying_symbol,
            right=UnderlyingQuote.f.symbol,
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
