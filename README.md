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

## Grouped Calculations

Use `group_by` to collect field values from the latest cached rows in a group,
and `group_key` to identify that group in the result:

```python
from flux import group_by, group_key

@flux.register
def account_total(
    account_id: Annotated[str, group_key(Position.account_id)],
    values: Annotated[
        list[float], group_by(Position.market_value, by=Position.account_id)
    ],
) -> AccountTotal:
    return AccountTotal(account_id=account_id, value=sum(values))
```

Configure `cache_key` to return a unique, stable position ID for each `Position`
and the account ID for each `AccountTotal`. Row identity and grouping are
separate: keying positions by account would overwrite other positions in that
account. Output models still use the configured `cache_key` function.

Run a complete example with multiple grouped columns, row replacements, a move
between accounts, and removal:

```bash
python examples/group_by.py
```

Grouped inputs are lists in row-insertion order, aligned across columns using
the same `by` field. Replacing a row preserves its order; removing and reinserting
it places it last. Convert lists with `np.asarray(values, dtype=np.float64)` to
feed NumPy/Numba calculations. The function receives fresh lists, but mutable
field values inside those lists are not deep-copied.

An update recalculates its affected group; moving a row recalculates both the old
and new groups. Call `flux.remove(Position, position_id)` to remove a member.
When the last member leaves, the function runs with empty lists and the old group
key, so it can emit a zero total. Removing an absent row returns `[]`. With
`AsyncFlux`, await both `process_update(...)` and `remove(...)`; grouped functions
may themselves be async.

All grouped parameters in a function must use one `by` field from one source
model; `group_key` is optional. Group keys must be hashable (`None` is supported).
Grouped parameters cannot be mixed with scalar parameters, joins, or an anchor
in the same function. Instead, calculate per-row values with a join, then group
those results in a downstream function. The scheduler waits for all upstream
rows affected by an update before running the aggregate. Independent groups
have no guaranteed execution order.

Grouping uses current cached rows, not historical events or time windows.
Register functions before processing updates; registration alone does not emit
aggregates. Submit replacement models rather than mutating cached objects in
place. Removal recalculates groups but does not automatically retract scalar or
join outputs whose inputs become unavailable; remove such derived rows explicitly
when needed. Empty-group result models remain cached until explicitly removed.

## Rolling Windows

`window(...)` supplies a list of retained event values to any registered
calculation. For example, a rolling five-minute high:

```python
from datetime import timedelta
from flux import group_key, window

@flux.register
def rolling_high(
    symbol: Annotated[str, group_key(Trade.symbol)],
    prices: Annotated[
        list[float],
        window(Trade.price, by=Trade.symbol, order_by=Trade.timestamp,
               duration=timedelta(minutes=5)),
    ],
) -> RollingHigh:
    return RollingHigh(symbol=symbol, price=max(prices, default=None))
```

Here `RollingHigh.price` must allow `None` for empty windows. For the last 100
arrivals per symbol instead, use `window(Trade.price, by=Trade.symbol, size=100)`.
Count windows use arrival order and do not accept `order_by`. Specify exactly
one of a positive integer `size` or a positive `timedelta` `duration`.

Run the complete rolling-high/VWAP example:

```bash
python examples/windows.py
```

Multiple window columns in one function must use the same source model, grouping
field, and window specification. Lists stay aligned; time windows sort by event
timestamp, with arrival order breaking ties. `group_key(...)` is optional.
Functions may use ordinary Python, NumPy, or Numba after converting the lists.
Window inputs cannot be mixed with scalar, join, or `group_by` inputs in the same
function. Upstream functions can produce the event models they need. Register
window functions before feeding their source rows.

### Event and clock semantics

Each `process_update` is a new event for window purposes, including repeated
updates with the same cache key. Windows do not deduplicate event IDs or interpret
updates as corrections. Older events retain their original group when a newer
event with the same cache key belongs to a different group. Removing a cached row
with `remove(Model, key)` also removes **all retained events with that cache key**
from its windows. Evicted events are not restored to fill a window after removal.

Time windows require timezone-aware `datetime` values. Each window specification
has a watermark shared across its groups: the highest timestamp it has observed,
or the latest explicit time advancement. Its active interval is
`(watermark - duration, watermark]`; the lower boundary is excluded. An incoming
event can advance the watermark and expire events in other groups. Late events
inside the interval are accepted; older ones are ignored by that window, while
the ordinary latest-row cache still processes the update normally.

Call `flux.advance_time(aware_datetime)` during quiet periods to expire all time
windows. The time must not precede any window's current watermark. No wall-clock
timer runs automatically. Advancing time leaves count windows and latest-row
caches unchanged. Empty windows emit empty lists once when their last events
leave, allowing the function to publish an empty result. Repeated advancement
without membership changes emits nothing. Calculations run after affected
upstream rows have been processed, and their result models propagate normally.

`AsyncFlux` supports the same annotations and async functions; await
`process_update`, `remove`, and `advance_time`. Calls on one engine should be
serialized. This initial API provides rolling windows, not tumbling/session
windows, watermarks with a separate lateness allowance, or historical revisions.

### Memory

Window histories are separate from the latest-row cache. Matching window
specifications share storage across columns and functions, retaining deep copies
of only the requested field values plus event metadata. Different specifications
retain independent histories. Returned lists are also copied so functions cannot
mutate retained history.

Count history is bounded by `size` per active group; time history depends on the
event rate within `duration`. Expired history and empty history groups are freed.
Latest-row caches and result models keep their existing retention behavior. For
a window-only stream, `cache_key=lambda model: model.symbol` keeps one latest row
per symbol while windows retain its events. Using a unique cache key per event
will still grow the ordinary cache until those rows are explicitly removed.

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
