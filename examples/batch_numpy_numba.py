"""Pass a whole portfolio through NumPy and Numba functions in one update."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from numba import njit
from pydantic import ConfigDict, model_validator

from flux import Flux, FluxModel


class ArrayModel(FluxModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)


class PositionBatch(ArrayModel):
    portfolio_id: str
    quantities: np.ndarray
    entry_prices: np.ndarray
    current_prices: np.ndarray

    @model_validator(mode="after")
    def validate_columns(self) -> PositionBatch:
        columns = (self.quantities, self.entry_prices, self.current_prices)
        for column in columns:
            if column.ndim != 1 or column.dtype != np.dtype("float64"):
                raise ValueError("columns must be one-dimensional float64 arrays")
            if not np.isfinite(column).all():
                raise ValueError("columns must contain only finite values")
        if len({column.size for column in columns}) != 1:
            raise ValueError("columns must have equal lengths and aligned rows")
        return self


class BatchPnl(ArrayModel):
    portfolio_id: str
    pnl: np.ndarray


class PnlSummary(FluxModel):
    portfolio_id: str
    total_pnl: float
    gains: float
    losses: float


flux = Flux(cache_key=lambda model: model.portfolio_id)


@flux.register
def calculate_pnl(
    portfolio_id: Annotated[str, PositionBatch.portfolio_id],
    quantities: Annotated[np.ndarray, PositionBatch.quantities],
    entry_prices: Annotated[np.ndarray, PositionBatch.entry_prices],
    current_prices: Annotated[np.ndarray, PositionBatch.current_prices],
) -> BatchPnl:
    """NumPy calculates every position's P&L in a single array expression."""
    return BatchPnl(
        portfolio_id=portfolio_id,
        pnl=quantities * (current_prices - entry_prices),
    )


@njit
def pnl_totals(pnl: np.ndarray) -> tuple[float, float]:
    """Numba compiles this loop; Pydantic and Flux stay in the Python wrapper."""
    gains = 0.0
    losses = 0.0
    for value in pnl:
        if value > 0:
            gains += value
        else:
            losses += value
    return gains, losses


@flux.register
def summarize_pnl(
    portfolio_id: Annotated[str, BatchPnl.portfolio_id],
    pnl: Annotated[np.ndarray, BatchPnl.pnl],
) -> PnlSummary:
    """Reduce the batch using the compiled kernel, then return a normal model."""
    gains, losses = pnl_totals(pnl)
    return PnlSummary(
        portfolio_id=portfolio_id,
        total_pnl=gains + losses,
        gains=gains,
        losses=losses,
    )


def main() -> None:
    # Each row represents one position; negative quantities represent shorts.
    batch = PositionBatch(
        portfolio_id="demo",
        quantities=np.array([10.0, -5.0, 20.0]),
        entry_prices=np.array([100.0, 50.0, 25.0]),
        current_prices=np.array([110.0, 55.0, 23.0]),
    )
    # One update triggers both functions, each operating on the entire batch.
    for result in flux.process_update(batch):
        print(result)


if __name__ == "__main__":
    main()
