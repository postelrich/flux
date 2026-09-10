"""Bounded event histories, independent of Flux's latest-row cache."""

from __future__ import annotations

from collections.abc import Hashable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel

from flux._cache import CacheKey, _Change
from flux.references import FieldRef, WindowedFieldRef


def _utc(value: datetime) -> datetime:
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise TypeError("window timestamps must be timezone-aware datetimes")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class _WindowSpec:
    by: FieldRef
    size: int | None
    order_by: FieldRef | None
    duration: timedelta | None

    @classmethod
    def from_ref(cls, ref: WindowedFieldRef) -> _WindowSpec:
        return cls(ref.by, ref.size, ref.order_by, ref.duration)


@dataclass
class _Event:
    key: CacheKey
    time: datetime | None
    values: dict[str, object]


class _WindowState:
    def __init__(self, spec: _WindowSpec, watermark: datetime | None) -> None:
        self.spec = spec
        self.watermark = watermark
        self.fields: set[str] = set()
        self.groups: dict[Hashable, list[_Event]] = {}

    def validate(self, model: BaseModel) -> None:
        try:
            hash(getattr(model, self.spec.by.name))
        except TypeError as exc:
            raise TypeError(
                f"window group key {self.spec.by} must be hashable"
            ) from exc
        if self.spec.order_by is not None:
            _utc(getattr(model, self.spec.order_by.name))

    def advance(self, watermark: datetime) -> set[Hashable]:
        self.watermark = watermark
        affected = set()
        for group, events in list(self.groups.items()):
            # Comparing deltas avoids underflow near datetime.min.
            kept = [
                event for event in events if watermark - event.time < self.spec.duration
            ]
            if len(kept) != len(events):
                affected.add(group)
                if kept:
                    self.groups[group] = kept
                else:
                    del self.groups[group]
        return affected

    def update(self, change: _Change) -> set[Hashable]:
        if change.new is None:
            affected = set()
            for group, events in list(self.groups.items()):
                kept = [event for event in events if event.key != change.key]
                if len(kept) != len(events):
                    affected.add(group)
                    if kept:
                        self.groups[group] = kept
                    else:
                        del self.groups[group]
            return affected

        model = change.new
        group = getattr(model, self.spec.by.name)
        time = None
        affected = set()
        if self.spec.order_by is not None:
            time = _utc(getattr(model, self.spec.order_by.name))
            if self.watermark is None or time > self.watermark:
                affected.update(self.advance(time))
            if self.watermark - time >= self.spec.duration:
                return affected  # Too late to belong to this window.

        event = _Event(
            change.key,
            time,
            {name: deepcopy(getattr(model, name)) for name in self.fields},
        )
        events = self.groups.setdefault(group, [])
        events.append(event)
        if self.spec.size is not None:
            del events[: -self.spec.size]
        else:
            events.sort(key=lambda event: event.time)  # Stable ties: arrival order.
        affected.add(group)
        return affected


class _Windows:
    def __init__(self) -> None:
        self.states: dict[_WindowSpec, _WindowState] = {}
        self.watermark: datetime | None = None

    def register(self, refs: list[WindowedFieldRef]) -> _WindowSpec:
        spec = _WindowSpec.from_ref(refs[0])
        state = self.states.setdefault(spec, _WindowState(spec, self.watermark))
        state.fields.update(ref.source.name for ref in refs)
        return spec

    def validate(self, model: BaseModel) -> None:
        for spec, state in self.states.items():
            if spec.by.model_type is type(model):
                state.validate(model)

    def update(self, change: _Change) -> dict[_WindowSpec, set[Hashable]]:
        return {
            spec: state.update(change)
            for spec, state in self.states.items()
            if spec.by.model_type is change.model_type
        }

    def advance(self, watermark: datetime) -> dict[_WindowSpec, set[Hashable]]:
        watermark = _utc(watermark)
        clocks = [
            state.watermark
            for state in self.states.values()
            if state.spec.duration is not None
        ]
        if any(
            clock is not None and watermark < clock
            for clock in [self.watermark, *clocks]
        ):
            raise ValueError("watermark cannot move backwards")
        self.watermark = watermark
        return {
            spec: state.advance(watermark)
            for spec, state in self.states.items()
            if spec.duration is not None
        }

    def values(self, ref: WindowedFieldRef, group: Hashable) -> list:
        state = self.states[_WindowSpec.from_ref(ref)]
        # Protect retained history from mutation by user functions.
        return [
            deepcopy(event.values[ref.source.name])
            for event in state.groups.get(group, ())
        ]
