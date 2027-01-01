"""Typed specifications give the same system as dictionaries (#59)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from op_system import (
    UnknownSpecKeyWarning,
    compile_spec,
    normalize_rhs,
    structural_model_json,
    validate_spec,
)
from op_system._errors import InvalidRhsSpecError, UnsupportedFeatureError
from op_system._spec_keys import _COMMON_KEYS, _KIND_KEYS
from op_system.models import (
    Chain,
    ChainEntry,
    ExprSpec,
    Kernel,
    SystemSpec,
    Transition,
    TransitionsSpec,
    as_mapping,
    parse_spec,
)

GUIDE = Path(__file__).parents[2] / "docs/guides/typed-specifications.md"

EXPR: dict[str, Any] = {
    "kind": "expr",
    "axes": [
        {"name": "age", "coords": ["y", "o"]},
        {
            "name": "x",
            "type": "continuous",
            "domain": {"lb": 1, "ub": 100},
            "size": 3,
            "spacing": "log",
        },
    ],
    "state": ["S[age, x]"],
    "aliases": {"total[x]": "sum_over(S[age:a, x], age=a)"},
    "equations": {"S[age, x]": "-b[age]*S[age, x] + c*total[x]"},
    "initial_state": {"S[age, x]": "s0"},
    "meta": {"note": None},
}
TRANSITIONS: dict[str, Any] = {
    "kind": "transitions",
    "axes": [{"name": "age", "coords": ["y", "o"]}],
    "state": ["S[age]", "I[age]", "R[age]"],
    "chain": [
        {
            "name": "I[age]",
            "length": 2,
            "forward": "g",
            "entry": {"from": "S[age]", "rate": "b", "catalysts": "auto"},
            "exit": {"to": "R[age]"},
        }
    ],
    "transitions": [
        {
            "name": "loss",
            "from": "R[age]",
            "to": "S[age]",
            "rate": "w",
            "reactants": [{"state": "R[age]", "order": 1}],
        },
        {"from": None, "to": "S[age]", "rate": "births"},
        {"coord_shift": {"age": "y -> o"}, "apply_to": ["S", "R"], "rate": "aging"},
    ],
    "parameters": {"b": {"support": "positive"}},
}


@pytest.mark.parametrize("spec", [EXPR, TRANSITIONS], ids=["expr", "transitions"])
def test_typed_and_plain_specifications_agree(spec: dict[str, Any]) -> None:
    """The equations, metadata and identity are the same, also through JSON."""
    plain = normalize_rhs(spec)
    typed = parse_spec(spec)
    adapter: TypeAdapter[ExprSpec | TransitionsSpec] = TypeAdapter(SystemSpec)
    text = json.dumps(as_mapping(typed))
    for other in (typed, adapter.validate_json(text)):
        rhs = normalize_rhs(other)
        assert rhs.state_names == plain.state_names
        assert list(rhs.equations) == list(plain.equations)
        assert dict(rhs.meta) == dict(plain.meta)
        assert structural_model_json(compile_spec(other)) == structural_model_json(
            compile_spec(spec)
        )
    assert validate_spec(typed).cost == validate_spec(spec).cost
    assert validate_spec(typed).ok


@pytest.mark.parametrize("exclude_unset", [False, True])
@pytest.mark.parametrize("spec", [EXPR, TRANSITIONS], ids=["expr", "transitions"])
def test_reserialized_model_is_the_same_model(
    spec: dict[str, Any], *, exclude_unset: bool
) -> None:
    """A model survives its own dump, in Python and JSON form."""
    typed = parse_spec(spec)
    dumped = typed.model_dump(exclude_unset=exclude_unset)
    text = typed.model_dump_json(exclude_unset=exclude_unset)
    for other in (
        type(typed).model_validate(dumped),
        type(typed).model_validate_json(text),
    ):
        assert other == typed
        assert structural_model_json(compile_spec(other)) == structural_model_json(
            compile_spec(spec)
        )


def test_unused_transition_fields_may_be_none() -> None:
    """The types allow None, so the model does too."""
    flow = Transition(source="S", to="I", rate="b", name=None, reactants=None)
    spec = TransitionsSpec(state=("S", "I"), transitions=(flow,))
    assert as_mapping(spec)["transitions"] == [{"from": "S", "to": "I", "rate": "b"}]
    assert compile_spec(spec).param_names == ("b",)


@pytest.mark.parametrize("name", [{}, {"name": "flow"}])
def test_dictionary_reactants_must_be_a_list(name: dict[str, str]) -> None:
    """A tuple is refused, and not accepted without the checks of a list."""
    reactants = ({"state": "Q", "order": 1},)
    flow = {"from": "S", "to": "R", "rate": "g", "reactants": reactants} | name
    with pytest.raises(InvalidRhsSpecError, match="reactants must be a list or 'auto'"):
        compile_spec({"state": ["S", "R"], "transitions": [flow]})


def test_subclass_defaults_are_used() -> None:
    """A default replaced in a subclass reaches the compiler, also in an entry."""

    class Previous(ExprSpec):
        time_interpolation: Literal["linear", "previous"] = "previous"

    class Decay(Transition):
        rate: str = "decay"

    class Model(TransitionsSpec):
        state: tuple[str, ...] = ("S", "I")
        transitions: tuple[Transition, ...] = (Decay(source="S", to="I"),)

    previous = Previous(state=("x",), equations={"x": "-k*x"})
    assert normalize_rhs(previous).meta["time_interpolation"] == "previous"
    compiled = compile_spec(Model())
    assert compiled.state_names == ("S", "I")
    assert compiled.param_names == ("decay",)


def test_subclass_may_redeclare_a_field() -> None:
    """Pydantic drops the alias ``from`` of a redeclared field."""

    class Infection(Transition):
        source: str | None = "S"

    class Entry(ChainEntry):
        source: str = "S"

    class Table(Kernel):
        value: Any = np.ones((2, 2))

    spec = TransitionsSpec(state=("S", "I"), transitions=(Infection(to="I", rate="b"),))
    assert normalize_rhs(spec).equations == ("-(b * S)", "b * S")
    chain = Chain(name="I", length=2, forward=("g", "g"), entry=Entry(rate="b"))
    spec = TransitionsSpec(state=("S", "I"), chain=(chain,), transitions=())
    assert as_mapping(spec)["chain"][0]["entry"] == {"from": "S", "rate": "b"}
    kernels = as_mapping(
        ExprSpec(state=("x",), equations={"x": "-x"}, kernels=(Table(name="K"),))
    )["kernels"]
    assert kernels[0]["value"].shape == (2, 2)


def test_large_integer_bounds() -> None:
    """Integer bounds give the same grid as the equal floats."""
    grids = [
        normalize_rhs({
            "axes": [
                {
                    "name": "a",
                    "type": "continuous",
                    "domain": {"lb": -bound, "ub": bound},
                    "size": 2,
                }
            ],
            "state": ["x"],
            "equations": {"x": "-x"},
        }).meta["axes"][0]["coords"]
        for bound in (10**308, float(10**308))
    ]
    np.testing.assert_array_equal(*grids)


@pytest.mark.parametrize("model", [ExprSpec, TransitionsSpec])
def test_models_have_the_keys_that_the_compiler_reads(
    model: type[ExprSpec | TransitionsSpec],
) -> None:
    """A key added to one list must be added to the other."""
    kind = model.model_fields["kind"].default
    assert set(model.model_fields) == _COMMON_KEYS | _KIND_KEYS[kind]


def test_kind_is_inferred_from_the_blocks() -> None:
    """Dictionaries and models follow the same rule."""
    flows: dict[str, Any] = {
        "state": ["a", "b"],
        "transitions": [{"from": "a", "to": "b", "rate": "k"}],
    }
    equations: dict[str, Any] = {"state": ["a"], "equations": {"a": "-k*a"}}
    for spec, kind in ((flows, "transitions"), (equations, "expr")):
        assert parse_spec(spec).kind == kind
        assert compile_spec(spec).state_names == tuple(spec["state"])
    assert validate_spec(flows).ok
    # An explicit kind is never replaced.
    with (
        pytest.warns(UnknownSpecKeyWarning, match="requires kind 'transitions'"),
        pytest.raises(InvalidRhsSpecError, match="equations"),
    ):
        compile_spec(flows | {"kind": "expr"})
    with pytest.raises(InvalidRhsSpecError, match="equations is required"):
        parse_spec(flows | {"kind": "expr"})
    # With both blocks, the default kind applies, as before.
    with pytest.warns(UnknownSpecKeyWarning, match="'transitions' is ignored"):
        compile_spec(equations | {"transitions": []})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"impulse": []}, "impulse is not a known field"),
        ({"state": "S"}, "state must be a list"),
        ({"state": None}, "state must be a list"),
        ({"state": ["S", " "]}, "state[1] must be a non-empty string"),
        ({"axes": [{"name": "age"}]}, "axes[0].coords is required"),
        ({"axes": [{"name": "a", "type": "x"}]}, "axes[0].type must be 'categorical'"),
        ({"transitions": ["S"]}, "transitions[0] must be a mapping"),
        ({"transitions": [{"source": "S", "to": "R", "rate": "g"}]}, "transitions[0]"),
        (
            {"transitions": [{"coord_shift": {"axis": "age"}, "apply_to": ["S"]}]},
            "transitions[0].coord_shift step +1 on axis 'age' moves",
        ),
        ({"chain": [{"name": "I", "length": 1}]}, "chain[0].length must be >= 2"),
        ({"kernels": [{"name": "K", "form": "x"}]}, "kernels[0].form 'x' is not"),
        ({"time_interpolation": "x"}, "time_interpolation Input should be"),
        ({"kind": "other"}, "specification must be a mapping of kind 'expr' or"),
    ],
)
def test_errors_name_the_place(change: dict[str, Any], message: str) -> None:
    """Messages have the form that the compiler uses."""
    with pytest.raises(InvalidRhsSpecError, match=re.escape(message)):
        parse_spec(TRANSITIONS | change)


@pytest.mark.parametrize("spec", [None, [], "state"])
def test_parse_spec_needs_a_mapping(spec: Any) -> None:  # ruff: ignore[any-type]
    """Other values give the package's own error."""
    with pytest.raises(InvalidRhsSpecError, match="must be a mapping"):
        parse_spec(spec)


def test_references_are_checked_by_the_compiler() -> None:
    """A model holds structure only."""
    spec = TransitionsSpec(
        state=("S",), transitions=(Transition(source="S", to="Q", rate="g"),)
    )
    with pytest.raises((InvalidRhsSpecError, UnsupportedFeatureError), match="Q"):
        compile_spec(spec)
    assert not validate_spec(spec).ok


def test_system_spec_as_a_field() -> None:
    """Other Pydantic models can hold a specification."""

    class Study(BaseModel):
        system: SystemSpec

    study = Study.model_validate({"system": TRANSITIONS})
    assert isinstance(study.system, TransitionsSpec)
    assert Study(system=study.system) == study
    assert Study.model_validate_json(study.model_dump_json()) == study
    with pytest.raises(ValidationError):
        Study.model_validate({"system": {"kind": "other"}})


def test_state_axes_need_an_axis() -> None:
    """An empty list is refused, as in the compiler."""
    with pytest.raises(InvalidRhsSpecError, match="must be a non-empty list"):
        parse_spec(EXPR | {"state_axes": {"S": []}})


def _fence(marker: str) -> str:
    match = re.search(
        rf"<!-- {marker} -->\n```python\n(.*?)```", GUIDE.read_text("utf-8"), re.DOTALL
    )
    assert match is not None
    return match[1]


def test_guide_examples() -> None:
    """The documented model, error and schema are real."""
    names: dict[str, Any] = {}
    exec(_fence("typed-specification"), names)  # ruff: ignore[exec-builtin] - our own guide
    rates = names["compiled"].eval_fn(
        0.0, np.array([1.0, 2.0, 3.0, 4.0]), beta=np.array([0.5, 1.0]), aging=0.1
    )
    np.testing.assert_allclose(rates, [-0.6, -1.9, 0.2, 2.3])
    source = _fence("typed-specification-error")
    with pytest.raises(InvalidRhsSpecError) as error:
        exec(source, {})  # ruff: ignore[exec-builtin] - our own guide
    shown = " ".join(line[2:] for line in source.splitlines() if line.startswith("# "))
    assert str(error.value).endswith(shown)
    exec(_fence("typed-specification-schema"), names)  # ruff: ignore[exec-builtin] - our own guide
    assert {"ExprSpec", "TransitionsSpec"} <= set(names["schema"]["$defs"])
