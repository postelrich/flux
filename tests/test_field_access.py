from typing import Annotated, ClassVar, Generic, TypeVar

import pytest
from pydantic import Field, PrivateAttr, ValidationError

from flux import FieldRef, Flux, FluxModel


def test_direct_fields_preserve_validation_defaults_and_instance_access() -> None:
    class Quote(FluxModel):
        symbol: str
        price: float = 10.0
        tags: list[str] = Field(default_factory=list)
        exchange: ClassVar[str] = "demo"
        _secret: str = PrivateAttr(default="private")

        @property
        def doubled(self) -> float:
            return self.price * 2

    assert Quote.price == FieldRef(Quote, "price") == Quote.f.price
    assert Quote.price.annotation is float
    assert repr(Quote.price) == "Quote.price"
    assert Quote.exchange == "demo"
    assert isinstance(Quote.doubled, property)
    with pytest.raises(AttributeError):
        _ = Quote.missing
    with pytest.raises(ValidationError):
        Quote()
    quote = Quote(symbol="ABC")
    assert quote.price == 10.0
    assert quote.doubled == 20.0
    assert quote._secret == "private"
    assert quote.model_dump() == {"symbol": "ABC", "price": 10.0, "tags": []}
    assert Quote.model_json_schema()["required"] == ["symbol"]
    quote.price = 11.0
    assert quote.price == 11.0
    assert Quote.price == Quote.f.price
    assert quote.tags is not Quote(symbol="DEF").tags


@pytest.mark.filterwarnings("error")
def test_inheritance_keeps_fields_bound_to_child_without_changing_defaults() -> None:
    class Parent(FluxModel):
        required: int
        defaulted: int = 3
        items: list[int] = Field(default_factory=list)

    class Child(Parent):
        required: int
        extra: str = "child"

    assert Child.required == FieldRef(Child, "required")
    assert Child.defaulted == FieldRef(Child, "defaulted")
    assert Child.required != Parent.required
    with pytest.raises(ValidationError):
        Child()
    assert Child(required=1).model_dump() == {
        "required": 1,
        "defaulted": 3,
        "items": [],
        "extra": "child",
    }


def test_generics_and_model_rebuild() -> None:
    T = TypeVar("T")

    class Box(FluxModel, Generic[T]):
        value: T

    assert Box[int].value == FieldRef(Box[int], "value")
    assert Box[int].value.annotation is int
    assert Box[int](value="2").value == 2
    Box[int].model_rebuild(force=True)
    assert Box[int].value == Box[int].f.value


def test_legacy_and_direct_annotations_can_be_mixed() -> None:
    class Input(FluxModel):
        x: int
        y: int

    class Output(FluxModel):
        value: int

    engine = Flux()

    @engine.register
    def add(x: Annotated[int, Input.x], y: Annotated[int, Input.f.y]) -> Output:
        return Output(value=x + y)

    assert engine.process_update(Input(x=2, y=3)) == [Output(value=5)]


def test_field_reference_can_be_used_as_bare_annotation() -> None:
    class Input(FluxModel):
        x: int

    class Output(FluxModel):
        value: int

    engine = Flux()

    @engine.register
    def double(x: Input.x) -> Output:
        return Output(value=x * 2)

    assert engine.process_update(Input(x=3)) == [Output(value=6)]
