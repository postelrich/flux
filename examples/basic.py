from typing import Annotated

from flux import Flux, FluxModel


class Result(FluxModel):
    y: int


class Incremented(FluxModel):
    value: int


def foo(x: int) -> Result:
    return Result(y=x)


flux = Flux()


@flux.register
def bar(y: Annotated[int, Result.f.y]) -> Incremented:
    return Incremented(value=y + 1)


def main() -> None:
    result = foo(1)
    print(flux.process_update(result))


if __name__ == "__main__":
    main()
