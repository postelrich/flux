"""A dependency-driven calculation engine for Pydantic models."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Hashable
from contextvars import ContextVar
from dataclasses import dataclass
from inspect import Parameter, Signature, isawaitable, signature
from types import SimpleNamespace
from typing import (
    Annotated,
    Any,
    ClassVar,
    TypeVar,
    get_args,
    get_origin,
    get_type_hints,
)

import networkx as nx
from pydantic import BaseModel

_FuncT = TypeVar("_FuncT", bound=Callable[..., Any])
CacheKey = Hashable | None
CacheKeyFunc = Callable[[BaseModel], CacheKey]


class CycleError(ValueError):
    """Raised when registering a function would introduce a dependency cycle."""

    pass


_MISSING = object()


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
class _Input:
    name: str
    ref: FieldRef | JoinedFieldRef


@dataclass(frozen=True)
class _Node:
    func: Callable[..., Any]
    inputs: tuple[_Input, ...]
    return_type: type[BaseModel]
    anchor: type[BaseModel] | None


class _FluxBase:
    """Shared registration, cache, and dependency-graph behavior for Flux engines."""

    def __init__(self, cache_key: CacheKeyFunc | None = None) -> None:
        """Initialize an engine.

        Args:
            cache_key: Optional function that groups model updates into isolated
                caches. Without one, all updates share a single cache.
        """
        self.adj: defaultdict[FieldRef, list[_Node]] = defaultdict(list)
        self.graph = nx.DiGraph()
        self.cache_key = cache_key
        self.model_cache: defaultdict[type[BaseModel], dict[CacheKey, BaseModel]] = (
            defaultdict(dict)
        )
        self.field_index: defaultdict[
            FieldRef,
            defaultdict[Hashable, set[CacheKey]],
        ] = defaultdict(lambda: defaultdict(set))
        self.val_cache: defaultdict[CacheKey, dict[FieldRef, Any]] = defaultdict(dict)

    def register(
        self,
        func: _FuncT | None = None,
        *,
        anchor: type[BaseModel] | None = None,
    ) -> _FuncT | Callable[[_FuncT], _FuncT]:
        """Register a dependency function, optionally as a decorator.

        Function parameters must use ``Annotated`` metadata containing a field
        reference. A function may specify an anchor model when it uses joins.
        The function must return a Pydantic model type.
        """
        if func is None:
            return lambda wrapped: self._register(wrapped, anchor=anchor)
        return self._register(func, anchor=anchor)

    def _register(
        self,
        func: _FuncT,
        *,
        anchor: type[BaseModel] | None,
    ) -> _FuncT:
        sig = signature(func)
        hints = get_type_hints(func, include_extras=True)

        inputs = tuple(
            self._input(func, param, hints) for param in sig.parameters.values()
        )
        return_type = self._return_type(
            func, hints.get("return", sig.return_annotation)
        )
        anchor = self._anchor_for(func, inputs, anchor)
        node = _Node(func=func, inputs=inputs, return_type=return_type, anchor=anchor)
        edges = _dependency_edges_for(node)

        self._raise_if_cycle(node, edges)

        for field_ref in _trigger_fields_for(node):
            self.adj[field_ref].append(node)
        self.graph.add_edges_from(edges)

        return func

    @staticmethod
    def _input(
        func: Callable[..., Any],
        param: Parameter,
        hints: dict[str, Any],
    ) -> _Input:
        if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
            raise TypeError(f"{func.__name__} cannot use *args or **kwargs")
        if param.kind is Parameter.POSITIONAL_ONLY:
            raise TypeError(f"{func.__name__}.{param.name} cannot be positional-only")

        annotation = hints.get(param.name, param.annotation)
        field_ref = _field_ref_from_annotation(annotation)
        if field_ref is None:
            raise TypeError(
                f"{func.__name__}.{param.name} must be annotated as "
                "Annotated[<field type>, SomeModel.some_field] or a join(...)"
            )
        return _Input(name=param.name, ref=field_ref)

    @staticmethod
    def _return_type(func: Callable[..., Any], annotation: Any) -> type[BaseModel]:
        if annotation is Signature.empty:
            raise TypeError(
                f"{func.__name__} must declare a Pydantic model return type"
            )
        if not isinstance(annotation, type) or not issubclass(annotation, BaseModel):
            raise TypeError(f"{func.__name__} must return a Pydantic model type")
        return annotation

    def _cache_key_for(self, model: BaseModel) -> CacheKey:
        if self.cache_key is None:
            return None
        return self.cache_key(model)

    def _inputs_available(self, cache_key: CacheKey, node: _Node) -> bool:
        if node.anchor is not None and cache_key not in self.model_cache[node.anchor]:
            return False

        return all(
            self._resolve_input(cache_key, input_) is not _MISSING
            for input_ in node.inputs
        )

    def _kwargs_for(self, cache_key: CacheKey, node: _Node) -> dict[str, Any]:
        return {
            input_.name: self._resolve_input(cache_key, input_)
            for input_ in node.inputs
        }

    def _resolve_input(self, cache_key: CacheKey, input_: _Input) -> Any:
        if isinstance(input_.ref, FieldRef):
            return self.val_cache[cache_key].get(input_.ref, _MISSING)

        anchor_model = self.model_cache[input_.ref.left.model_type].get(cache_key)
        if anchor_model is None:
            return _MISSING

        left_value = getattr(anchor_model, input_.ref.left.name)
        source_model = self._joined_model_for(input_.ref, left_value)
        if source_model is None:
            return _MISSING
        return getattr(source_model, input_.ref.source.name)

    def _joined_model_for(
        self,
        field_ref: JoinedFieldRef,
        left_value: Any,
    ) -> BaseModel | None:
        source_keys = self.field_index[field_ref.right].get(left_value, set())
        if not source_keys:
            return None
        if len(source_keys) > 1:
            raise ValueError(
                f"join on {field_ref.right} matched {len(source_keys)} rows"
            )
        source_key = next(iter(source_keys))
        return self.model_cache[field_ref.source.model_type][source_key]

    def _candidate_cache_keys(
        self,
        node: _Node,
        updated_key: CacheKey,
        updated_ref: FieldRef,
    ) -> set[CacheKey]:
        if node.anchor is None:
            return {updated_key}

        if updated_ref.model_type is node.anchor:
            return {updated_key}

        candidate_keys: set[CacheKey] = set()
        updated_model = self.model_cache[updated_ref.model_type].get(updated_key)
        if updated_model is None:
            return candidate_keys

        for input_ in node.inputs:
            if not isinstance(input_.ref, JoinedFieldRef):
                continue
            if input_.ref.source.model_type is not updated_ref.model_type:
                continue

            right_value = getattr(updated_model, input_.ref.right.name)
            candidate_keys.update(
                self.field_index[input_.ref.left].get(right_value, set())
            )

        return candidate_keys

    @staticmethod
    def _anchor_for(
        func: Callable[..., Any],
        inputs: tuple[_Input, ...],
        anchor: type[BaseModel] | None,
    ) -> type[BaseModel] | None:
        join_anchors = {
            input_.ref.left.model_type
            for input_ in inputs
            if isinstance(input_.ref, JoinedFieldRef)
        }

        if anchor is None:
            if not join_anchors:
                return None
            if len(join_anchors) > 1:
                raise TypeError(f"{func.__name__} must declare an explicit anchor")
            anchor = next(iter(join_anchors))

        if not isinstance(anchor, type) or not issubclass(anchor, BaseModel):
            raise TypeError(f"{func.__name__} anchor must be a Pydantic model type")

        for input_ in inputs:
            if isinstance(input_.ref, FieldRef):
                if input_.ref.model_type is not anchor:
                    raise TypeError(
                        f"{func.__name__}.{input_.name} must use anchor model "
                        f"{anchor.__name__} or join(...)"
                    )
                continue

            if input_.ref.left.model_type is not anchor:
                raise TypeError(
                    f"{func.__name__}.{input_.name} join left field must belong "
                    f"to anchor model {anchor.__name__}"
                )

        return anchor

    def _remove_from_indexes(self, cache_key: CacheKey, model: BaseModel) -> None:
        model_type = type(model)
        for field_ref in _field_refs_for_model_type(model_type):
            value = getattr(model, field_ref.name)
            if not _is_hashable(value):
                continue

            keys = self.field_index[field_ref].get(value)
            if keys is None:
                continue

            keys.discard(cache_key)
            if not keys:
                del self.field_index[field_ref][value]

    def _add_to_indexes(self, cache_key: CacheKey, model: BaseModel) -> None:
        model_type = type(model)
        for field_ref in _field_refs_for_model_type(model_type):
            value = getattr(model, field_ref.name)
            if _is_hashable(value):
                self.field_index[field_ref][value].add(cache_key)

    @staticmethod
    def _validate_result(node: _Node, result: Any) -> BaseModel:
        if not isinstance(result, node.return_type):
            raise TypeError(
                f"{node.func.__name__} returned {type(result).__name__}, "
                f"expected {node.return_type.__name__}"
            )
        return result

    def _store(self, model: BaseModel) -> tuple[CacheKey, list[FieldRef]]:
        cache_key = self._cache_key_for(model)
        model_type = type(model)
        refs = _field_refs_for_model_type(model_type)

        old_model = self.model_cache[model_type].get(cache_key)
        if old_model is not None:
            self._remove_from_indexes(cache_key, old_model)

        self.model_cache[model_type][cache_key] = model
        self._add_to_indexes(cache_key, model)

        cache = self.val_cache[cache_key]
        for field_ref in refs:
            cache[field_ref] = getattr(model, field_ref.name)

        return cache_key, refs

    def _raise_if_cycle(
        self,
        node: _Node,
        edges: list[tuple[FieldRef, FieldRef]],
    ) -> None:
        proposed = self.graph.copy()
        proposed.add_edges_from(edges)

        try:
            cycle = nx.find_cycle(proposed)
        except nx.NetworkXNoCycle:
            return

        self_loop = next(
            (source for source, target in cycle if source == target),
            None,
        )
        if self_loop is not None:
            raise CycleError(
                f"registering {node.func.__name__} would create a dependency "
                f"cycle: {self_loop} depends on itself"
            )

        raise CycleError(
            f"registering {node.func.__name__} would create a dependency "
            f"cycle: {_format_cycle(cycle)}"
        )


class Flux(_FluxBase):
    """Synchronously process model updates through registered dependencies."""

    def process_update(self, update: BaseModel) -> list[BaseModel]:
        """Store an update and return all downstream models it produces.

        Raises:
            TypeError: If a registered function returns an awaitable. Use
                :class:`AsyncFlux` for async dependency functions.
        """
        results: list[BaseModel] = []
        cache_key, refs = self._store(update)
        queue = deque((cache_key, field_ref) for field_ref in refs)
        ran: set[tuple[_Node, CacheKey]] = set()

        while queue:
            cache_key, updated_ref = queue.popleft()

            for node in self.adj.get(updated_ref, ()):
                for run_key in self._candidate_cache_keys(node, cache_key, updated_ref):
                    run_id = (node, run_key)
                    if run_id in ran or not self._inputs_available(run_key, node):
                        continue

                    result = node.func(**self._kwargs_for(run_key, node))
                    if isawaitable(result):
                        _close_awaitable(result)
                        raise TypeError(
                            f"{node.func.__name__} returned an awaitable; use AsyncFlux"
                        )
                    result = self._validate_result(node, result)

                    ran.add(run_id)
                    results.append(result)
                    result_cache_key, refs = self._store(result)
                    queue.extend((result_cache_key, field_ref) for field_ref in refs)

        return results


class AsyncFlux(_FluxBase):
    """Asynchronously process model updates through registered dependencies."""

    async def process_update(self, update: BaseModel) -> list[BaseModel]:
        """Store an update and return all resulting downstream models.

        Registered functions may be synchronous or asynchronous; awaitable
        results are awaited before their output models are propagated.
        """
        results: list[BaseModel] = []
        cache_key, refs = self._store(update)
        queue = deque((cache_key, field_ref) for field_ref in refs)
        ran: set[tuple[_Node, CacheKey]] = set()

        while queue:
            cache_key, updated_ref = queue.popleft()

            for node in self.adj.get(updated_ref, ()):
                for run_key in self._candidate_cache_keys(node, cache_key, updated_ref):
                    run_id = (node, run_key)
                    if run_id in ran or not self._inputs_available(run_key, node):
                        continue

                    result = node.func(**self._kwargs_for(run_key, node))
                    if isawaitable(result):
                        result = await result
                    result = self._validate_result(node, result)

                    ran.add(run_id)
                    results.append(result)
                    result_cache_key, refs = self._store(result)
                    queue.extend((result_cache_key, field_ref) for field_ref in refs)

        return results


def _close_awaitable(value: Any) -> None:
    close = getattr(value, "close", None)
    if close is not None:
        close()


def _field_refs_for_model_type(model_type: type[BaseModel]) -> list[FieldRef]:
    return [
        FieldRef(model_type=model_type, name=name) for name in model_type.model_fields
    ]


def _dependency_edges_for(node: _Node) -> list[tuple[FieldRef, FieldRef]]:
    outputs = _field_refs_for_model_type(node.return_type)
    return [
        (field_ref, output)
        for field_ref in _dependency_fields_for(node)
        for output in outputs
    ]


def _dependency_fields_for(node: _Node) -> set[FieldRef]:
    field_refs: set[FieldRef] = set()
    for input_ in node.inputs:
        if isinstance(input_.ref, FieldRef):
            field_refs.add(input_.ref)
            continue
        field_refs.update((input_.ref.source, input_.ref.left, input_.ref.right))
    return field_refs


def _trigger_fields_for(node: _Node) -> set[FieldRef]:
    return _dependency_fields_for(node)


def _format_cycle(cycle: list[tuple[FieldRef, FieldRef]]) -> str:
    if not cycle:
        return ""

    refs = [cycle[0][0], *(target for _, target in cycle)]
    return " -> ".join(repr(ref) for ref in refs)


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _field_ref_from_annotation(annotation: Any) -> FieldRef | JoinedFieldRef | None:
    if isinstance(annotation, FieldRef | JoinedFieldRef):
        return annotation

    if get_origin(annotation) is Annotated:
        for metadata in get_args(annotation)[1:]:
            if isinstance(metadata, FieldRef | JoinedFieldRef):
                return metadata

    return None
