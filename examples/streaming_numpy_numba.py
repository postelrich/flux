"""Simulate quote ticks and value two portfolios in bounded batches.

Run: python examples/streaming_numpy_numba.py --ticks 40 --batch-size 5
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numba import njit
from pydantic import ConfigDict, model_validator

from flux import AsyncFlux, FluxModel

SYMBOLS = ("ALPHA", "BETA", "GAMMA", "DELTA")
INITIAL_PRICES = np.array([100.0, 50.0, 25.0, 200.0])


@dataclass(frozen=True)
class Quote:
    sequence: int
    symbol: str
    price: float


class PortfolioFrame(FluxModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    portfolio_id: str
    sequence: int
    quantities: np.ndarray
    entry_prices: np.ndarray
    prices: np.ndarray

    @model_validator(mode="after")
    def validate_arrays(self) -> PortfolioFrame:
        # Every column follows SYMBOLS, including zero-quantity positions.
        for column in (self.quantities, self.entry_prices, self.prices):
            if column.shape != (len(SYMBOLS),) or column.dtype != np.float64:
                raise ValueError("columns must be float64 vectors aligned with SYMBOLS")
            if not np.isfinite(column).all():
                raise ValueError("columns must be finite")
        return self


class PositionMetrics(FluxModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    portfolio_id: str
    sequence: int
    pnl: np.ndarray
    exposure: np.ndarray


class PortfolioRisk(FluxModel):
    portfolio_id: str
    sequence: int
    pnl: float
    gross_exposure: float
    net_exposure: float
    largest_position_share: float


class RiskSignal(FluxModel):
    portfolio_id: str
    sequence: int
    pnl: float
    gross_exposure: float
    largest_position_share: float
    breached: bool


@njit
def risk_kernel(
    pnl: np.ndarray, exposure: np.ndarray
) -> tuple[float, float, float, float]:
    """Fuse several reductions in one compiled pass over the positions."""
    total_pnl = 0.0
    gross = 0.0
    net = 0.0
    largest = 0.0
    for i in range(pnl.size):
        total_pnl += pnl[i]
        absolute = abs(exposure[i])
        gross += absolute
        net += exposure[i]
        largest = max(largest, absolute)
    return total_pnl, gross, net, largest / gross if gross else 0.0


def build_engine(loss_limit: float = 50.0) -> AsyncFlux:
    engine = AsyncFlux(cache_key=lambda model: model.portfolio_id)

    @engine.register
    def mark_positions(
        portfolio_id: Annotated[str, PortfolioFrame.portfolio_id],
        sequence: Annotated[int, PortfolioFrame.sequence],
        quantities: Annotated[np.ndarray, PortfolioFrame.quantities],
        entry_prices: Annotated[np.ndarray, PortfolioFrame.entry_prices],
        prices: Annotated[np.ndarray, PortfolioFrame.prices],
    ) -> PositionMetrics:
        return PositionMetrics(
            portfolio_id=portfolio_id,
            sequence=sequence,
            pnl=quantities * (prices - entry_prices),
            exposure=quantities * prices,
        )

    @engine.register
    def summarize_risk(
        portfolio_id: Annotated[str, PositionMetrics.portfolio_id],
        sequence: Annotated[int, PositionMetrics.sequence],
        pnl: Annotated[np.ndarray, PositionMetrics.pnl],
        exposure: Annotated[np.ndarray, PositionMetrics.exposure],
    ) -> PortfolioRisk:
        total, gross, net, concentration = risk_kernel(pnl, exposure)
        return PortfolioRisk(
            portfolio_id=portfolio_id,
            sequence=sequence,
            pnl=total,
            gross_exposure=gross,
            net_exposure=net,
            largest_position_share=concentration,
        )

    @engine.register
    def check_limits(
        portfolio_id: Annotated[str, PortfolioRisk.portfolio_id],
        sequence: Annotated[int, PortfolioRisk.sequence],
        pnl: Annotated[float, PortfolioRisk.pnl],
        gross_exposure: Annotated[float, PortfolioRisk.gross_exposure],
        concentration: Annotated[float, PortfolioRisk.largest_position_share],
    ) -> RiskSignal:
        return RiskSignal(
            portfolio_id=portfolio_id,
            sequence=sequence,
            pnl=pnl,
            gross_exposure=gross_exposure,
            largest_position_share=concentration,
            breached=pnl < -loss_limit or concentration > 0.60,
        )

    return engine


async def simulated_quotes(
    ticks: int, interval: float, seed: int
) -> AsyncIterator[Quote]:
    rng = np.random.default_rng(seed)
    prices = INITIAL_PRICES.copy()
    for sequence in range(1, ticks + 1):
        await asyncio.sleep(interval)
        index = int(rng.integers(len(SYMBOLS)))
        prices[index] *= np.exp(rng.normal(0.0, 0.005))
        yield Quote(sequence, SYMBOLS[index], float(prices[index]))


async def portfolio_frames(
    quotes: AsyncIterator[Quote], batch_size: int
) -> AsyncIterator[PortfolioFrame]:
    """Coalesce ticks into latest-price snapshots; flush a final partial batch."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    books = {
        "balanced": np.array([10.0, 20.0, 40.0, 5.0]),
        "long-short": np.array([30.0, -10.0, 0.0, -2.0]),
    }
    indexes = {symbol: index for index, symbol in enumerate(SYMBOLS)}
    prices = INITIAL_PRICES.copy()
    pending = 0
    sequence = 0

    def snapshots() -> list[PortfolioFrame]:
        return [
            PortfolioFrame(
                portfolio_id=portfolio_id,
                sequence=sequence,
                quantities=quantities.copy(),
                entry_prices=INITIAL_PRICES.copy(),
                prices=prices.copy(),
            )
            for portfolio_id, quantities in books.items()
        ]

    async for quote in quotes:
        prices[indexes[quote.symbol]] = quote.price
        sequence = quote.sequence
        pending += 1
        if pending == batch_size:
            for frame in snapshots():
                yield frame
            pending = 0
    if pending:
        for frame in snapshots():
            yield frame


async def run(ticks: int, batch_size: int, interval: float, seed: int) -> None:
    # Compile before consuming ticks. AsyncFlux still runs CPU work inline;
    # awaiting process_update serializes updates and provides backpressure here.
    risk_kernel(np.zeros(len(SYMBOLS)), np.zeros(len(SYMBOLS)))
    engine = build_engine()
    quotes = simulated_quotes(ticks, interval, seed)
    async for frame in portfolio_frames(quotes, batch_size):
        for result in await engine.process_update(frame):
            if isinstance(result, RiskSignal):
                status = "ALERT" if result.breached else "OK"
                print(
                    f"tick={result.sequence:04d} {result.portfolio_id:10s} "
                    f"pnl={result.pnl:8.2f} gross={result.gross_exposure:8.2f} "
                    f"concentration={result.largest_position_share:6.1%} {status}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--interval", type=float, default=0.1, help="seconds per tick")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.ticks < 1 or args.batch_size < 1:
        parser.error("--ticks and --batch-size must be positive")
    if not np.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be finite and nonnegative")
    try:
        asyncio.run(run(args.ticks, args.batch_size, args.interval, args.seed))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
