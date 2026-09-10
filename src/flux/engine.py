"""Synchronous and asynchronous entry points for the Flux engine."""

from __future__ import annotations

from inspect import isawaitable

from pydantic import BaseModel

from flux._cache import CacheKey, _Change
from flux._core import CycleError as CycleError
from flux._core import _FluxBase
from flux.references import FieldRef as FieldRef
from flux.references import FluxModel as FluxModel
from flux.references import JoinedFieldRef as JoinedFieldRef
from flux.references import join as join


class Flux(_FluxBase):
    """Synchronously process model updates through registered dependencies."""

    def process_update(self, update: BaseModel) -> list[BaseModel]:
        """Store a row and return downstream models, including affected groups."""
        return self._run(self._store(update))

    def remove(
        self, model_type: type[BaseModel], cache_key: CacheKey
    ) -> list[BaseModel]:
        """Remove a cached row and recalculate its groups; absent rows are a no-op.

        Empty groups receive empty lists. Scalar/join outputs whose inputs are
        now missing are retained, rather than automatically retracted.
        """
        return self._run(self._remove(model_type, cache_key))

    def _run(self, change: _Change | None) -> list[BaseModel]:
        results = []
        calls = self._propagate(change)
        try:
            call = next(calls, None)
            while call is not None:
                node, kwargs = call
                result = node.func(**kwargs)
                if isawaitable(result):
                    close = getattr(result, "close", None)
                    if close is not None:
                        close()
                    raise TypeError(
                        f"{node.func.__name__} returned an awaitable; use AsyncFlux"
                    )
                result = self._validate_result(node, result)
                results.append(result)
                try:
                    call = calls.send(result)
                except StopIteration:
                    break
        finally:
            calls.close()
        return results


class AsyncFlux(_FluxBase):
    """Process updates with synchronous or asynchronous dependency functions."""

    async def process_update(self, update: BaseModel) -> list[BaseModel]:
        """Store a row and await its downstream calculations."""
        return await self._run(self._store(update))

    async def remove(
        self, model_type: type[BaseModel], cache_key: CacheKey
    ) -> list[BaseModel]:
        """Remove a row and await recalculation; see :meth:`Flux.remove`."""
        return await self._run(self._remove(model_type, cache_key))

    async def _run(self, change: _Change | None) -> list[BaseModel]:
        results = []
        calls = self._propagate(change)
        try:
            call = next(calls, None)
            while call is not None:
                node, kwargs = call
                result = node.func(**kwargs)
                if isawaitable(result):
                    result = await result
                result = self._validate_result(node, result)
                results.append(result)
                try:
                    call = calls.send(result)
                except StopIteration:
                    break
        finally:
            calls.close()
        return results
