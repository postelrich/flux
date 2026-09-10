"""Model fields and dependency references used in function annotations."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, ClassVar

from pydantic import BaseModel


@dataclass(frozen=True)
class FieldRef:
    """A reference to a named field on a Pydantic model type.

    Instances are exposed as class attributes on :class:`FluxModel` and used as metadata
    in ``Annotated`` function parameters.
    """

    model_type: type[BaseModel]
    name: str

    @property
    def annotation(self) -> Any:
        """Return the Pydantic annotation declared for this field."""
        return self.model_type.model_fields[self.name].annotation

    def __repr__(self) -> str:
        """Return a compact, human-readable representation of the reference."""
        return f"{self.model_type.__name__}.{self.name}"


@dataclass(frozen=True)
class JoinedFieldRef:
    """A field reference resolved by joining a source model to an anchor model."""

    source: FieldRef
    left: FieldRef
    right: FieldRef


def join(source: FieldRef, *, left: FieldRef, right: FieldRef) -> JoinedFieldRef:
    """Create a reference to ``source`` resolved through an equality join.

    ``left`` belongs to the anchor model and ``right`` belongs to the source
    model. Their values are matched to locate the source model whose ``source``
    field is supplied to a registered function.
    """
    if source.model_type is not right.model_type:
        raise TypeError("join source and right fields must belong to the same model")
    return JoinedFieldRef(source=source, left=left, right=right)


_constructing_bases: ContextVar[frozenset[type]] = ContextVar(
    "_constructing_bases", default=frozenset()
)


class _FluxModelMeta(type(BaseModel)):
    def __new__(
        mcs, name: str, bases: tuple[type, ...], namespace: dict, **kwargs: Any
    ):
        # Pydantic probes base attributes while collecting inherited fields.
        # Hide synthetic references during those probes so they cannot become
        # defaults or produce spurious field-shadowing warnings.
        token = _constructing_bases.set(
            _constructing_bases.get()
            | {ancestor for base in bases for ancestor in base.__mro__}
        )
        try:
            return super().__new__(mcs, name, bases, namespace, **kwargs)
        finally:
            _constructing_bases.reset(token)

    def __getattr__(cls, name: str) -> Any:
        # Only use this class's references, installed after field collection.
        # Inheriting the parent's namespace here would change field defaults.
        refs = cls.__dict__.get("f")
        if cls not in _constructing_bases.get() and isinstance(refs, SimpleNamespace):
            if name in vars(refs):
                return vars(refs)[name]
        return super().__getattr__(name)


class FluxModel(BaseModel, metaclass=_FluxModelMeta):
    """Base model exposing field references directly on the model class.

    ``Order.price`` declares a dependency in ``Annotated[float, Order.price]``;
    ``order.price`` still returns the instance value. ``Order.f.price`` remains
    available for compatibility and fields that collide with class attributes.
    """

    f: ClassVar[SimpleNamespace]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Populate ``f`` with :class:`FieldRef` instances after model creation."""
        super().__pydantic_init_subclass__(**kwargs)
        cls.f = SimpleNamespace(
            **{name: FieldRef(cls, name) for name in cls.model_fields}
        )


@dataclass(frozen=True)
class GroupedFieldRef:
    """Collect a field from the latest rows sharing a grouping value."""

    source: FieldRef
    by: FieldRef


@dataclass(frozen=True)
class GroupKeyRef:
    """Inject the value identifying the group currently being calculated."""

    by: FieldRef


def group_by(source: FieldRef, *, by: FieldRef) -> GroupedFieldRef:
    """Collect values in stable row-insertion order, aligned across grouped fields."""
    if not isinstance(source, FieldRef) or not isinstance(by, FieldRef):
        raise TypeError("group_by source and by must be field references")
    if source.model_type is not by.model_type:
        raise TypeError("group_by source and by must belong to the same model")
    return GroupedFieldRef(source=source, by=by)


def group_key(by: FieldRef) -> GroupKeyRef:
    """Inject a group's hashable key into a registered function."""
    if not isinstance(by, FieldRef):
        raise TypeError("group_key requires a field reference")
    return GroupKeyRef(by=by)


@dataclass(frozen=True)
class WindowedFieldRef:
    """Collect a field from a rolling count or event-time window."""

    source: FieldRef
    by: FieldRef
    size: int | None = None
    order_by: FieldRef | None = None
    duration: timedelta | None = None

    def __post_init__(self) -> None:
        refs = [self.source, self.by]
        if self.order_by is not None:
            refs.append(self.order_by)
        if not all(isinstance(ref, FieldRef) for ref in refs):
            raise TypeError("window arguments must be field references")
        if any(ref.model_type is not self.source.model_type for ref in refs):
            raise TypeError("window fields must belong to the same model")
        if (self.size is None) == (self.duration is None):
            raise ValueError("window requires exactly one of size or duration")
        if self.size is not None:
            if type(self.size) is not int or self.size < 1:
                raise ValueError("window size must be a positive integer")
            if self.order_by is not None:
                raise ValueError("count windows use arrival order, without order_by")
        else:
            if not isinstance(self.duration, timedelta) or self.duration <= timedelta(
                0
            ):
                raise ValueError("window duration must be a positive timedelta")
            if self.order_by is None:
                raise ValueError("time windows require order_by")


def window(
    source: FieldRef,
    *,
    by: FieldRef,
    size: int | None = None,
    order_by: FieldRef | None = None,
    duration: timedelta | None = None,
) -> WindowedFieldRef:
    """Collect the last ``size`` arrivals or events in a rolling ``duration``.

    Time windows require timezone-aware datetimes in ``order_by`` and include
    events in (watermark - duration, watermark]. Every update is a new event,
    even when it replaces a row with the same cache key.
    """
    return WindowedFieldRef(source, by, size, order_by, duration)
