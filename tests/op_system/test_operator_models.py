"""Typed models for the entries of ``operators`` (#422)."""

from __future__ import annotations

import json
import re
from operator import itemgetter
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from op_system import compile_spec, normalize_rhs, structural_model_json
from op_system._errors import InvalidRhsSpecError
from op_system._spec_keys import _ENTRY_KEYS, _NESTED_KEYS
from op_system.models import (
    AdvectionOperator,
    AxisKernel,
    AxisKernelOperator,
    CustomOperator,
    ExprSpec,
    JumpIntegralOperator,
    JumpKernel,
    SystemSpec,
    as_mapping,
    parse_spec,
)

MATRIX = {"params": {"matrix": "J"}, "param_axes": {"J": ["x", "x"]}}
ADVECTION: dict[str, Any] = {
    "kind": "advection",
    "name": "drift",
    "axis": "x",
    "velocity": "v",
    "direction": "decreasing",
    "bc": "reflecting",
    "apply_to": ["S[x]"],
}
JUMP: dict[str, Any] = {
    "kind": "jump_integral",
    "axis": "x",
    "rate": 2,
    "direction": "up",
    "kernel": {"form": "matrix", **MATRIX},
}
GENERATOR: dict[str, Any] = {
    "kind": "axis_kernel",
    "axis": "x",
    "velocity": 2,
    "kernel": {"form": "generator", **MATRIX},
}
TRANSFER: dict[str, Any] = {
    "kind": "axis_kernel",
    "axis": "x",
    "kernel": {
        "form": "stochastic",
        "params": {"matrix": "J", "uptake": "nu"},
        "param_axes": MATRIX["param_axes"],
        "transfer": {"axis": "a", "source": "p", "target": "q", "rate": ["nu"]},
    },
}
DIFFUSION: dict[str, Any] = {"kind": "diffusion", "axis": "x", "rate": "D"}
OPERATORS = [
    ADVECTION,
    {**ADVECTION, "kind": "transport", "velocity": 1},
    JUMP,
    GENERATOR,
    TRANSFER,
    DIFFUSION,
]


def _spec(*operators: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "expr",
        "axes": [
            {"name": "x", "type": "ordinal", "coords": ["i", "j"]},
            {"name": "a", "coords": ["p", "q"]},
        ],
        "state": ["S[x]", "T"],
        "equations": {"S[x]": "0", "T": "0"},
        "operators": list(operators),
    }


@pytest.mark.parametrize("operator", OPERATORS, ids=itemgetter("kind"))
def test_typed_and_plain_operators_agree(operator: dict[str, Any]) -> None:
    """Descriptors and identity are the same, also through JSON."""
    spec = _spec(operator)
    plain = compile_spec(spec)
    typed = parse_spec(spec)
    adapter: TypeAdapter[Any] = TypeAdapter(SystemSpec)
    for other in (
        typed,
        as_mapping(typed),
        adapter.validate_json(json.dumps(as_mapping(typed))),
        type(typed).model_validate(typed.model_dump(exclude_unset=True)),
    ):
        compiled = compile_spec(other)
        assert compiled.operators == plain.operators
    assert structural_model_json(compile_spec(typed)) == structural_model_json(
        compile_spec(as_mapping(typed))
    )


def test_python_models_need_no_kind() -> None:
    """The kind of a model is known, and is written in the dictionary."""
    spec = ExprSpec.model_validate({
        **_spec(),
        "operators": (
            AdvectionOperator(axis="x", velocity="v"),
            JumpIntegralOperator(
                axis="x",
                rate="r",
                kernel=JumpKernel(params={"matrix": "J"}, param_axes={"J": ("x", "x")}),
            ),
            AxisKernelOperator(
                axis="x",
                kernel=AxisKernel(
                    form="generator",
                    params={"matrix": "J"},
                    param_axes={"J": ("x", "x")},
                ),
            ),
            CustomOperator(kind="Diffusion", axis="x", rate="D"),
        ),
    })
    kinds = [operator.kind for operator in compile_spec(spec).operators]
    assert kinds == ["advection", "jump_integral", "axis_kernel", "diffusion"]
    written = as_mapping(spec)["operators"]
    assert written[0] == {"kind": "advection", "axis": "x", "velocity": "v"}
    assert written[1]["kernel"]["form"] == "matrix"


@pytest.mark.parametrize(
    ("operator", "message"),
    [
        ({"kind": "zzz", "bogus": 1}, "operators[0].axis is required"),
        ({**DIFFUSION, "bogus": 1}, "operators[0].bogus is not a known field"),
        ({**ADVECTION, "rate": 1}, "operators[0].rate is not a known field"),
        ({**ADVECTION, "velocity": True}, "operators[0].velocity must be a non-empty"),
        ({**ADVECTION, "direction": "up"}, "operators[0].direction must be one of"),
        ({**ADVECTION, "apply_to": []}, "operators[0].apply_to must be a non-empty"),
        ({**JUMP, "bc": "periodic"}, "operators[0].bc must be 'reflecting'"),
        (
            {**JUMP, "kernel": {**JUMP["kernel"], "param_axes": {"J": ["x"]}}},
            "operators[0].kernel.param_axes['J'] must be [x, x]",
        ),
        (
            {**JUMP, "kernel": {**JUMP["kernel"], "params": {"matrix": "J", "b": 1}}},
            "operators[0].kernel.params must be a mapping that contains only 'matrix'",
        ),
        (
            {**GENERATOR, "kernel": TRANSFER["kernel"] | {"form": "generator"}},
            "operators[0].kernel.transfer requires form 'stochastic'",
        ),
        (
            {**TRANSFER, "axis": "a"},
            "operators[0].kernel.param_axes['J'] must be [a, a]",
        ),
        (
            {**TRANSFER, "kernel": TRANSFER["kernel"] | {"params": {"matrix": "J"}}},
            "operators[0].kernel.transfer.rate must list parameter names",
        ),
    ],
)
def test_errors_name_the_field(operator: dict[str, Any], message: str) -> None:
    """``parse_spec`` finds the errors that came only at compilation."""
    with pytest.raises(InvalidRhsSpecError, match=re.escape(message)):
        parse_spec(_spec(operator))


def test_all_errors_are_reported_at_once() -> None:
    """The compiler names every invalid field of an operator."""
    bad = {**ADVECTION, "velocity": "", "direction": "up", "name": " "}
    with pytest.raises(InvalidRhsSpecError) as caught:
        normalize_rhs(_spec(bad))
    for field in ("name", "velocity", "direction"):
        assert f"operators[0].{field} " in str(caught.value)


def test_compiler_keeps_keys_of_other_kinds() -> None:
    """A key that the kind does not read has no effect, and stays in the metadata."""
    rhs = normalize_rhs(_spec({**ADVECTION, "rate": "r"}))
    assert rhs.meta["operators"][0]["rate"] == "r"


def test_tuple_of_operators_is_checked() -> None:
    """A tuple was passed on without any check."""
    spec = _spec()
    with pytest.raises(InvalidRhsSpecError, match=r"operators\[0\]\.axis"):
        compile_spec(spec | {"operators": ({"kind": "zzz"},)})
    with pytest.raises(InvalidRhsSpecError, match="operators must be a list"):
        compile_spec(spec | {"operators": "advection"})
    listed = compile_spec(spec | {"operators": [ADVECTION]})
    assert compile_spec(spec | {"operators": (ADVECTION,)}).operators == (
        listed.operators
    )


@pytest.mark.parametrize("names", [["S"], ["S[x]"], [" S[x] ", "S"]])
def test_operator_can_be_limited_to_states_with_axes(names: list[str]) -> None:
    """Only states without axes were accepted."""
    (operator,) = compile_spec(_spec({**DIFFUSION, "apply_to": names})).operators
    assert operator.apply_to == ("S__x_i", "S__x_j")


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("U", "operators[0].apply_to[0]='U' not in state"),
        ("S[x=i]", "operators[0].apply_to[0]='S[x=i]' must be 'S' or 'S[x]'"),
        ("S[a]", "operators[0].apply_to[0]='S[a]' must be 'S' or 'S[x]'"),
        ("T[x]", "operators[0].apply_to[0]='T[x]' must be 'T'"),
    ],
)
def test_operator_needs_complete_states(name: str, message: str) -> None:
    """An engine would apply the operator to the whole state."""
    with pytest.raises(InvalidRhsSpecError, match=re.escape(message)):
        compile_spec(_spec({**DIFFUSION, "apply_to": [name]}))


def test_models_and_key_lists_agree() -> None:
    """A key added to one list must be added to the other."""
    models = (
        AdvectionOperator,
        JumpIntegralOperator,
        AxisKernelOperator,
        CustomOperator,
    )
    fields = {name for model in models for name in model.model_fields}
    assert fields == _ENTRY_KEYS["operators"]
    nested = {*JumpKernel.model_fields, *AxisKernel.model_fields}
    assert nested == _NESTED_KEYS["operators", "kernel"]


def test_invalid_model_fails_when_it_is_built() -> None:
    """A model checks its rules without a specification."""
    with pytest.raises(ValidationError, match=re.escape("must be [y, y]")):
        JumpIntegralOperator(
            axis="y",
            rate=1.0,
            kernel=JumpKernel(params={"matrix": "J"}, param_axes={"J": ("x", "x")}),
        )


def test_schema_lists_the_kinds() -> None:
    """Editors see the kinds and fields of operators."""
    text = json.dumps(TypeAdapter(SystemSpec).json_schema())
    for name in ("AdvectionOperator", "JumpIntegralOperator", "AxisKernelOperator"):
        assert name in text
