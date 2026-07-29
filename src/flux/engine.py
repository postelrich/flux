from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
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


class CycleError(ValueError):
    pass


@dataclass(frozen=True)
class FieldRef:
    model_type: type[BaseModel]
    name: str

    @property
    def annotation(self) -> Any:
        return self.model_type.model_fields[self.name].annotation

    def __repr__(self) -> str:
        return f"{self.model_type.__name__}.f.{self.name}"


class FluxModel(BaseModel):
    f: ClassVar[SimpleNamespace]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        cls.f = SimpleNamespace(
            **{name: FieldRef(cls, name) for name in cls.model_fields}
        )


@dataclass(frozen=True)
class _Input:
    name: str
    field_ref: FieldRef


@dataclass(frozen=True)
class _Node:
    func: Callable[..., Any]
    inputs: tuple[_Input, ...]
    return_type: type[BaseModel]


class _FluxBase:
    def __init__(self) -> None:
        self.adj: defaultdict[FieldRef, list[_Node]] = defaultdict(list)
        self.graph = nx.DiGraph()
        self.val_cache: dict[FieldRef, Any] = {}

    def register(self, func: _FuncT) -> _FuncT:
        sig = signature(func)
        hints = get_type_hints(func, include_extras=True)

        inputs = tuple(
            self._input(func, param, hints) for param in sig.parameters.values()
        )
        return_type = self._return_type(
            func, hints.get("return", sig.return_annotation)
        )
        node = _Node(func=func, inputs=inputs, return_type=return_type)
        edges = _dependency_edges_for(node)

        self._raise_if_cycle(node, edges)

        for input_ in inputs:
            self.adj[input_.field_ref].append(node)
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
                "Annotated[<field type>, SomeModel.f.some_field]"
            )
        return _Input(name=param.name, field_ref=field_ref)

    @staticmethod
    def _return_type(func: Callable[..., Any], annotation: Any) -> type[BaseModel]:
        if annotation is Signature.empty:
            raise TypeError(
                f"{func.__name__} must declare a Pydantic model return type"
            )
        if not isinstance(annotation, type) or not issubclass(annotation, BaseModel):
            raise TypeError(f"{func.__name__} must return a Pydantic model type")
        return annotation

    def _inputs_available(self, node: _Node) -> bool:
        return all(input_.field_ref in self.val_cache for input_ in node.inputs)

    def _kwargs_for(self, node: _Node) -> dict[str, Any]:
        return {input_.name: self.val_cache[input_.field_ref] for input_ in node.inputs}

    @staticmethod
    def _validate_result(node: _Node, result: Any) -> BaseModel:
        if not isinstance(result, node.return_type):
            raise TypeError(
                f"{node.func.__name__} returned {type(result).__name__}, "
                f"expected {node.return_type.__name__}"
            )
        return result

    def _store(self, model: BaseModel) -> list[FieldRef]:
        model_type = type(model)
        refs = _field_refs_for_model_type(model_type)

        for field_ref in refs:
            self.val_cache[field_ref] = getattr(model, field_ref.name)

        return refs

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
    def process_update(self, update: BaseModel) -> list[BaseModel]:
        results: list[BaseModel] = []
        queue = deque(self._store(update))
        ran: set[_Node] = set()

        while queue:
            updated_ref = queue.popleft()

            for node in self.adj.get(updated_ref, ()):
                if node in ran or not self._inputs_available(node):
                    continue

                result = node.func(**self._kwargs_for(node))
                if isawaitable(result):
                    _close_awaitable(result)
                    raise TypeError(
                        f"{node.func.__name__} returned an awaitable; use AsyncFlux"
                    )
                result = self._validate_result(node, result)

                ran.add(node)
                results.append(result)
                queue.extend(self._store(result))

        return results


class AsyncFlux(_FluxBase):
    async def process_update(self, update: BaseModel) -> list[BaseModel]:
        results: list[BaseModel] = []
        queue = deque(self._store(update))
        ran: set[_Node] = set()

        while queue:
            updated_ref = queue.popleft()

            for node in self.adj.get(updated_ref, ()):
                if node in ran or not self._inputs_available(node):
                    continue

                result = node.func(**self._kwargs_for(node))
                if isawaitable(result):
                    result = await result
                result = self._validate_result(node, result)

                ran.add(node)
                results.append(result)
                queue.extend(self._store(result))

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
    return [(input_.field_ref, output) for input_ in node.inputs for output in outputs]


def _format_cycle(cycle: list[tuple[FieldRef, FieldRef]]) -> str:
    if not cycle:
        return ""

    refs = [cycle[0][0], *(target for _, target in cycle)]
    return " -> ".join(repr(ref) for ref in refs)


def _field_ref_from_annotation(annotation: Any) -> FieldRef | None:
    if isinstance(annotation, FieldRef):
        return annotation

    if get_origin(annotation) is Annotated:
        for metadata in get_args(annotation)[1:]:
            if isinstance(metadata, FieldRef):
                return metadata

    return None
