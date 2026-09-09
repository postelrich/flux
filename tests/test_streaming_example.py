import asyncio
import importlib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("numba")
streaming = importlib.import_module("examples.streaming_numpy_numba")


def test_coalesces_quotes_and_flushes_independent_snapshots() -> None:
    async def quotes():
        yield streaming.Quote(1, "ALPHA", 101.0)
        yield streaming.Quote(2, "ALPHA", 102.0)
        yield streaming.Quote(3, "BETA", 48.0)

    async def collect():
        return [frame async for frame in streaming.portfolio_frames(quotes(), 2)]

    frames = asyncio.run(collect())
    assert [frame.sequence for frame in frames] == [2, 2, 3, 3]
    assert [frame.portfolio_id for frame in frames] == [
        "balanced",
        "long-short",
        "balanced",
        "long-short",
    ]
    np.testing.assert_array_equal(frames[0].prices, [102.0, 50.0, 25.0, 200.0])
    np.testing.assert_array_equal(frames[2].prices, [102.0, 48.0, 25.0, 200.0])
    assert not np.shares_memory(frames[0].prices, frames[1].prices)
    assert not np.shares_memory(frames[0].prices, frames[2].prices)


def test_streaming_chain_values_longs_and_shorts_and_isolates_portfolios() -> None:
    async def quotes():
        yield streaming.Quote(1, "ALPHA", 110.0)
        yield streaming.Quote(2, "BETA", 55.0)

    async def calculate():
        engine = streaming.build_engine()
        outputs = []
        async for frame in streaming.portfolio_frames(quotes(), 2):
            outputs.append(await engine.process_update(frame))
        return engine, outputs

    engine, outputs = asyncio.run(calculate())
    for results in outputs:
        assert [type(result) for result in results] == [
            streaming.PositionMetrics,
            streaming.PortfolioRisk,
            streaming.RiskSignal,
        ]
    balanced, long_short = (results[1] for results in outputs)
    assert balanced.pnl == pytest.approx(200.0)
    assert balanced.gross_exposure == pytest.approx(4200.0)
    assert balanced.net_exposure == pytest.approx(4200.0)
    assert long_short.pnl == pytest.approx(250.0)
    assert long_short.gross_exposure == pytest.approx(4250.0)
    assert long_short.net_exposure == pytest.approx(2350.0)
    assert long_short.largest_position_share == pytest.approx(3300 / 4250)
    assert not outputs[0][-1].breached
    assert outputs[1][-1].breached
    assert set(engine.model_cache[streaming.RiskSignal]) == {"balanced", "long-short"}


def test_zero_exposure_and_loss_limit() -> None:
    assert streaming.risk_kernel(np.zeros(4), np.zeros(4)) == (0.0, 0.0, 0.0, 0.0)

    async def calculate():
        engine = streaming.build_engine(loss_limit=50.0)
        return await engine.process_update(
            streaming.PortfolioFrame(
                portfolio_id="losing",
                sequence=1,
                quantities=np.ones(4),
                entry_prices=np.full(4, 100.0),
                prices=np.full(4, 80.0),
            )
        )

    signal = asyncio.run(calculate())[-1]
    assert signal.pnl == -80.0
    assert signal.largest_position_share == 0.25
    assert signal.breached
