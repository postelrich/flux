"""Registration, caches, and dependency scheduling shared by both engines."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import datetime
from inspect import Parameter, Signature, signature
from typing import Annotated, Any, TypeVar, get_args, get_origin, get_type_hints

import networkx as nx
from pydantic import BaseModel

from flux._cache import (
    CacheKey,
    CacheKeyFunc,
    _Cache,
    _Change,
    _field_refs_for_model_type,
)
from flux._windows import _Windows, _WindowSpec
from flux.references import (
    FieldRef,
    GroupedFieldRef,
    GroupKeyRef,
    JoinedFieldRef,
    WindowedFieldRef,
)

_FuncT = TypeVar("_FuncT", bound=Callable[..., Any])
_MISSING = object()


class CycleError(ValueError):
    """Raised when registration would introduce a dependency cycle."""


@dataclass(frozen=True)
class _Input:
    name: str
    ref: FieldRef | JoinedFieldRef | GroupedFieldRef | GroupKeyRef | WindowedFieldRef


@dataclass(frozen=True)
class _Node:
    func: Callable[..., Any]
    inputs: tuple[_Input, ...]
    return_type: type[BaseModel]
    anchor: type[BaseModel] | None
    group: FieldRef | None
    window: _WindowSpec | None = None


class _FluxBase(_Cache):
    """Shared registration, cache, and dependency-graph behavior for Flux engines."""

    def __init__(self, cache_key: CacheKeyFunc | None = None) -> None:
        """Initialize an engine.

        Args:
            cache_key: Optional function that groups model updates into isolated
                caches. Without one, all updates share a single cache.
        """
        self.adj: defaultdict[FieldRef, list[_Node]] = defaultdict(list)
        self.graph = nx.DiGraph()
        super().__init__(cache_key)
        self._windows = _Windows()
        self._window_nodes: defaultdict[_WindowSpec, list[_Node]] = defaultdict(list)

    def _store(self, model: BaseModel) -> _Change:
        self._windows.validate(model)
        return super()._store(model)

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
        group = self._group_for(inputs, anchor)
        windows = [i.ref for i in inputs if isinstance(i.ref, WindowedFieldRef)]
        spec = _WindowSpec.from_ref(windows[0]) if windows else None
        if windows and self.model_cache.get(group.model_type):
            raise ValueError("register window functions before processing source rows")
        if group is None:
            anchor = self._anchor_for(func, inputs, anchor)
        node = _Node(
            func=func,
            inputs=inputs,
            return_type=return_type,
            anchor=anchor,
            group=group,
            window=spec,
        )
        edges = _dependency_edges_for(node)

        self._raise_if_cycle(node, edges)

        if group is not None:
            for model in self.model_cache[group.model_type].values():
                self._validate_group_value(model, group)
            self._group_fields.add(group)

        if windows:
            self._windows.register(windows)
            self._window_nodes[spec].append(node)

        for field_ref in _trigger_fields_for(node):
            self.adj[field_ref].append(node)
        self.graph.add_edges_from(edges)

        return func

    @staticmethod
    def _group_for(
        inputs: tuple[_Input, ...], anchor: type[BaseModel] | None
    ) -> FieldRef | None:
        grouped = [
            i.ref
            for i in inputs
            if isinstance(i.ref, GroupedFieldRef | WindowedFieldRef)
        ]
        keys = [i.ref for i in inputs if isinstance(i.ref, GroupKeyRef)]
        if not grouped and not keys:
            return None
        if not grouped:
            raise TypeError("group_key requires at least one group_by or window input")
        if anchor is not None or any(
            not isinstance(i.ref, GroupedFieldRef | WindowedFieldRef | GroupKeyRef)
            for i in inputs
        ):
            raise TypeError(
                "group_by/window functions cannot mix scalar inputs, joins, or anchors"
            )
        groups = {ref.by for ref in [*grouped, *keys]}
        if len(groups) != 1:
            raise TypeError("all grouped inputs must use the same by field")
        windows = [ref for ref in grouped if isinstance(ref, WindowedFieldRef)]
        if windows and (
            len(windows) != len(grouped)
            or len({_WindowSpec.from_ref(ref) for ref in windows}) != 1
        ):
            raise TypeError("all window inputs must use the same window specification")
        return grouped[0].by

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
                "Annotated[<field type>, SomeModel.some_field], join(...), "
                "group_by(...), window(...), or group_key(...)"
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

    def _inputs_available(self, cache_key: CacheKey, node: _Node) -> bool:
        if node.group is not None:
            return True  # Empty groups are valid inputs too.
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
        if isinstance(input_.ref, WindowedFieldRef):
            return self._windows.values(input_.ref, cache_key)
        if isinstance(input_.ref, GroupKeyRef):
            return cache_key
        if isinstance(input_.ref, GroupedFieldRef):
            ref = input_.ref
            keys = self.field_index[ref.by].get(cache_key, set())
            ordered = sorted(
                keys, key=self._row_order[ref.source.model_type].__getitem__
            )
            return [
                getattr(self.model_cache[ref.source.model_type][key], ref.source.name)
                for key in ordered
            ]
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
        change: _Change,
    ) -> set[CacheKey]:
        models = [model for model in (change.old, change.new) if model is not None]
        if node.group is not None:
            return {getattr(model, node.group.name) for model in models}
        if node.anchor is None:
            return {change.key}

        if change.model_type is node.anchor:
            return {change.key}

        candidate_keys: set[CacheKey] = set()
        for input_ in node.inputs:
            if not isinstance(input_.ref, JoinedFieldRef):
                continue
            if input_.ref.source.model_type is not change.model_type:
                continue

            for model in models:
                right_value = getattr(model, input_.ref.right.name)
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

    @staticmethod
    def _validate_result(node: _Node, result: Any) -> BaseModel:
        if not isinstance(result, node.return_type):
            raise TypeError(
                f"{node.func.__name__} returned {type(result).__name__}, "
                f"expected {node.return_type.__name__}"
            )
        return result

    def _propagate(
        self, change: _Change | None, watermark: datetime | None = None
    ) -> Generator[tuple[_Node, dict[str, Any]], BaseModel, None]:
        """Yield ready calls in dependency order and accept their result models.

        Coalescing pending keys ensures group aggregates see all upstream rows
        changed by a single update (for example, a join with multiple anchors).
        """
        pending: dict[_Node, set[CacheKey]] = {}
        order = {ref: i for i, ref in enumerate(nx.topological_sort(self.graph))}

        def schedule_windows(affected) -> None:
            for spec, keys in affected.items():
                if keys:
                    for node in self._window_nodes[spec]:
                        pending.setdefault(node, set()).update(keys)

        def schedule(change: _Change) -> None:
            schedule_windows(self._windows.update(change))
            nodes = {
                node
                for ref in _field_refs_for_model_type(change.model_type)
                for node in self.adj.get(ref, ())
            }
            for node in nodes:
                if node.window is not None:
                    continue
                pending.setdefault(node, set()).update(
                    self._candidate_cache_keys(node, change)
                )

        if watermark is not None:
            schedule_windows(self._windows.advance(watermark))
        if change is not None:
            schedule(change)
        while pending:
            node = min(
                pending,
                key=lambda n: max(
                    (order[ref] for ref in _dependency_fields_for(n)), default=-1
                ),
            )
            keys = pending.pop(node)
            for key in keys:
                if not self._inputs_available(key, node):
                    continue
                result = yield node, self._kwargs_for(key, node)
                schedule(self._store(self._validate_result(node, result)))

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
        if isinstance(input_.ref, GroupedFieldRef | WindowedFieldRef):
            field_refs.update((input_.ref.source, input_.ref.by))
            if (
                isinstance(input_.ref, WindowedFieldRef)
                and input_.ref.order_by is not None
            ):
                field_refs.add(input_.ref.order_by)
            continue
        if isinstance(input_.ref, GroupKeyRef):
            field_refs.add(input_.ref.by)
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


def _field_ref_from_annotation(
    annotation: Any,
) -> (
    FieldRef | JoinedFieldRef | GroupedFieldRef | GroupKeyRef | WindowedFieldRef | None
):
    if isinstance(
        annotation,
        FieldRef | JoinedFieldRef | GroupedFieldRef | GroupKeyRef | WindowedFieldRef,
    ):
        return annotation

    if get_origin(annotation) is Annotated:
        for metadata in get_args(annotation)[1:]:
            if isinstance(
                metadata,
                FieldRef
                | JoinedFieldRef
                | GroupedFieldRef
                | GroupKeyRef
                | WindowedFieldRef,
            ):
                return metadata

    return None
