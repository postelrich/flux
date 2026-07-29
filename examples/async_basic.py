import asyncio
from typing import Annotated

from flux import AsyncFlux, FluxModel


class Result(FluxModel):
    y: int


class Incremented(FluxModel):
    value: int


async def foo(x: int) -> Result:
    await asyncio.sleep(0)
    return Result(y=x)


flux = AsyncFlux()


@flux.register
async def bar(y: Annotated[int, Result.f.y]) -> Incremented:
    await asyncio.sleep(0)
    return Incremented(value=y + 1)


async def main() -> None:
    result = await foo(1)
    print(await flux.process_update(result))


if __name__ == "__main__":
    asyncio.run(main())
