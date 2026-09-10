"""Latest-row storage, field indexes, and stable group membership ordering."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from itertools import count
from typing import Any

from pydantic import BaseModel

from flux.references import FieldRef

CacheKey = Hashable | None
CacheKeyFunc = Callable[[BaseModel], CacheKey]


@dataclass(frozen=True)
class _Change:
    key: CacheKey
    old: BaseModel | None
    new: BaseModel | None

    @property
    def model_type(self) -> type[BaseModel]:
        return type(self.new if self.new is not None else self.old)


class _Cache:
    def __init__(self, cache_key: CacheKeyFunc | None = None) -> None:
        self.cache_key = cache_key
        self.model_cache: defaultdict[type[BaseModel], dict[CacheKey, BaseModel]] = (
            defaultdict(dict)
        )
        self.field_index: defaultdict[
            FieldRef,
            defaultdict[Hashable, set[CacheKey]],
        ] = defaultdict(lambda: defaultdict(set))
        self.val_cache: defaultdict[CacheKey, dict[FieldRef, Any]] = defaultdict(dict)
        self._row_order: defaultdict[type[BaseModel], dict[CacheKey, int]] = (
            defaultdict(dict)
        )
        self._row_sequence = count()
        self._group_fields: set[FieldRef] = set()

    def _cache_key_for(self, model: BaseModel) -> CacheKey:
        if self.cache_key is None:
            return None
        return self.cache_key(model)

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
    def _validate_group_value(model: BaseModel, ref: FieldRef) -> None:
        if not _is_hashable(getattr(model, ref.name)):
            raise TypeError(f"group key {ref} must be hashable")

    def _store(self, model: BaseModel) -> _Change:
        cache_key = self._cache_key_for(model)
        model_type = type(model)
        refs = _field_refs_for_model_type(model_type)
        for ref in self._group_fields:
            if ref.model_type is model_type:
                self._validate_group_value(model, ref)

        old_model = self.model_cache[model_type].get(cache_key)
        if old_model is not None:
            self._remove_from_indexes(cache_key, old_model)

        self.model_cache[model_type][cache_key] = model
        if old_model is None:
            self._row_order[model_type][cache_key] = next(self._row_sequence)
        self._add_to_indexes(cache_key, model)

        cache = self.val_cache[cache_key]
        for field_ref in refs:
            cache[field_ref] = getattr(model, field_ref.name)

        return _Change(cache_key, old_model, model)

    def _remove(
        self, model_type: type[BaseModel], cache_key: CacheKey
    ) -> _Change | None:
        model = self.model_cache.get(model_type, {}).pop(cache_key, None)
        if model is None:
            return None
        self._remove_from_indexes(cache_key, model)
        del self._row_order[model_type][cache_key]
        cache = self.val_cache[cache_key]
        for ref in _field_refs_for_model_type(model_type):
            cache.pop(ref, None)
        if not cache:
            del self.val_cache[cache_key]
        return _Change(cache_key, model, None)


def _field_refs_for_model_type(model_type: type[BaseModel]) -> list[FieldRef]:
    return [
        FieldRef(model_type=model_type, name=name) for name in model_type.model_fields
    ]


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True
