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

## Development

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
