"""The transition model holds the same rules that normalization applies."""

from __future__ import annotations

from typing import Annotated, Any

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError, model_validator

from op_system import normalize_rhs
from op_system._axis_models import AxisDomain, CategoricalAxis, ContinuousAxis
from op_system._chain_models import Chain, ChainEntry, ChainExit
from op_system._errors import InvalidRhsSpecError
from op_system._kernel_models import Kernel
from op_system._model_tools import error_text, fail, mapping_of
from op_system._shift_models import CoordShift
from op_system._spec_keys import _ENTRY_KEYS, _NESTED_KEYS
from op_system._transition_models import Reactant, Transition


def _detail(*transitions: object, **spec: object) -> str:
    base: dict[str, object] = {"kind": "transitions", "state": ["S", "R"]}
    with pytest.raises(InvalidRhsSpecError) as caught:
        normalize_rhs(base | {"transitions": list(transitions)} | spec)
    return caught.value.detail or ""


def test_every_invalid_field_is_reported_at_once() -> None:
    """Nested reactants are reported by their place in the list."""
    reactants = [{"state": "S", "order": 1}, {"state": "", "order": 1.0, "zz": 1}]
    detail = _detail({"from": 3, "rate": " ", "name": "", "reactants": reactants})
    assert detail.split("; ") == [
        "transitions[0].from must be a non-empty string",
        "transitions[0].to must be a non-empty string",
        "transitions[0].rate must be a non-empty string",
        "transitions[0].name must be a non-empty string",
        "transitions[0].reactants[1].state must be a non-empty string",
        "transitions[0].reactants[1].order must be a positive integer",
        "transitions[0].reactants[1].zz is not a known field",
    ]


@pytest.mark.parametrize(
    ("transition", "detail"),
    [
        ({"reactants": "S"}, "reactants must be a list or 'auto'"),
        ({"reactants": None}, "reactants must be a list or 'auto'"),
        ({"reactants": [3]}, "reactants[0] must be a mapping"),
        ({"reactants": [{}]}, "reactants[0].state must be a non-empty string"),
        ({"name": None}, "name must be a non-empty string"),
    ],
)
def test_optional_fields_reject_null_and_other_types(
    transition: dict[str, object], detail: str
) -> None:
    """Only ``from`` accepts ``None``, which declares an inflow."""
    valid = {"from": None, "to": "S", "rate": "b"}
    assert normalize_rhs({
        "kind": "transitions",
        "state": ["S", "R"],
        "transitions": [valid],
    }).equations
    assert f"transitions[0].{detail}" in _detail(valid | transition)


@pytest.mark.parametrize(
    ("transition", "detail"),
    [
        ({"from": "S[a]", "rate": "g"}, ".to must be a non-empty string"),
        ({"from": "S[a]", "to": "Q[a]", "rate": "g"}, ".to='Q__a_x' not in state"),
        ({"from": "Q[a]", "to": "S[a]", "rate": "g"}, ".from='Q__a_x' not in state"),
        (
            {"from": "S[a:f]", "to": "R[a:t]", "rate": "g"},
            ": routing rate must reference",
        ),
    ],
)
def test_errors_name_the_entry_after_expansion(
    transition: dict[str, object], detail: str
) -> None:
    """An expanded ``coord_shift`` does not change the reported position."""
    shift = {"coord_shift": {"a": "x -> y"}, "apply_to": ["S", "R"], "rate": "g"}
    reported = _detail(
        shift,
        transition,
        axes=[{"name": "a", "coords": ["x", "y"]}],
        state=["S[a]", "R[a]"],
    )
    assert reported.startswith(f"transitions[1]{detail}")


@pytest.mark.parametrize("entry", [None, 3, "S -> R", []])
def test_an_entry_must_be_a_mapping(entry: object) -> None:
    """Other entries raise the specification error, not a ``TypeError``."""
    assert _detail(entry) == "transitions[0] must be a mapping"


@pytest.mark.parametrize(
    ("model", "keys"),
    [
        (CategoricalAxis, _ENTRY_KEYS["axes"] - {"domain", "size", "spacing"}),
        (ContinuousAxis, _ENTRY_KEYS["axes"]),
        (AxisDomain, _NESTED_KEYS["axes", "domain"]),
        (Chain, _ENTRY_KEYS["chain"]),
        (ChainEntry, _NESTED_KEYS["chain", "entry"]),
        (ChainExit, _NESTED_KEYS["chain", "exit"]),
        (
            Transition,
            _ENTRY_KEYS["transitions"] - {"apply_to", "catalysts", "coord_shift"},
        ),
        (CoordShift, _ENTRY_KEYS["transitions"] - {"from", "reactants", "to"}),
        (Reactant, {"state", "order"}),
        (Kernel, _ENTRY_KEYS["kernels"]),
    ],
)
def test_models_and_known_keys_agree(model: type[BaseModel], keys: set[str]) -> None:
    """The unknown-key warning and the models list the same keys."""
    fields = model.model_fields.items()
    assert {field.validation_alias or name for name, field in fields} == keys


def test_rules_in_nested_models_report_the_whole_path() -> None:
    """A rule that names its field keeps the place of the nested model."""

    class Item(BaseModel):
        a: int

        @model_validator(mode="after")
        def _check(self) -> Item:
            if self.a <= 0:
                fail("must be positive", field="a")
            return self

    class Block(BaseModel):
        items: list[Annotated[Item, mapping_of(Item)]]

    with pytest.raises(ValidationError) as caught:
        Block.model_validate({"items": [{"a": 0}]})
    text = error_text(caught.value, where="block[2]", missing={})
    assert text == "block[2].items[0].a must be positive"


def test_schema_accepts_rates_as_numbers_and_one_forward_rate() -> None:
    """The published schema describes what a user may write."""
    properties: dict[str, Any] = TypeAdapter(Chain).json_schema()["properties"]
    types = {option["type"] for option in properties["forward"]["anyOf"]}
    assert types == {"string", "number", "array"}


def test_dumped_models_use_the_names_of_the_specification() -> None:
    """``from`` is a keyword in Python, so the attribute is ``source``."""
    raw = {"from": "S", "to": "R", "rate": "g"}
    dumped = Transition.model_validate(raw).model_dump(exclude_none=True)
    assert dumped == raw
