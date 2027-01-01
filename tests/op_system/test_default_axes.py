"""Default axes of the states (#48)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_system import compile_spec
from op_system.models import as_mapping, parse_spec

AXES = [
    {"name": "age", "coords": ["young", "old"]},
    {"name": "vax", "coords": ["none", "full"]},
]
SHORT: dict[str, Any] = {
    "kind": "transitions",
    "axes": AXES,
    "default_state_axes": ["age", "vax"],
    "state": ["S", "I", "D[age]", "W[]"],
    "transitions": [
        {"from": "S[age,vax]", "to": "I[age,vax]", "rate": "beta[vax] * W"},
        {"from": "I[age,vax]", "to": "D[age]", "rate": "mu[age]"},
        {"from": None, "to": "W", "rate": "sum_over(I[age:a,vax:v], age=a, vax=v)"},
    ],
    "initial_state": {"S[age,vax]": {"shaped": "S0"}, "W": 0},
}
WRITTEN = {
    **{key: value for key, value in SHORT.items() if key != "default_state_axes"},
    "state": ["S[age,vax]", "I[age,vax]", "D[age]", "W"],
}


def test_transitions_equal_the_written_out_model() -> None:
    """The shorthand leaves no trace in the compiled system."""
    short, written = compile_spec(SHORT), compile_spec(WRITTEN)
    assert short.state_names == written.state_names
    assert len(short.state_names) == 11
    assert short.meta == written.meta
    state = np.arange(1.0, 12.0)
    parameters = {"beta": np.array([0.5, 0.25]), "mu": np.array([0.125, 2.0])}
    np.testing.assert_array_equal(
        short.eval_fn(0.0, state, **parameters),
        written.eval_fn(0.0, state, **parameters),
    )
    assert "default_state_axes" in SHORT  # The input is not changed.


def test_equations_and_typed_specifications() -> None:
    """Both kinds and the typed form have the key."""
    spec = {
        "kind": "expr",
        "axes": AXES,
        "default_state_axes": ["vax"],
        "state": ["x", "y[age,vax]"],
        "equations": {"x[vax]": "-k*x[vax]", "y[age,vax]": "x[vax]"},
    }
    for form in (spec, parse_spec(spec), as_mapping(parse_spec(spec))):
        compiled = compile_spec(form)
        assert compiled.state_names[:2] == ("x__vax_none", "x__vax_full")
        np.testing.assert_allclose(
            compiled.eval_fn(0.0, np.array([1.0, 2.0, 0, 0, 0, 0]), k=3.0),
            [-3.0, -6.0, 1.0, 2.0, 1.0, 2.0],
        )


def test_bare_states_stay_scalar_without_the_key() -> None:
    """Declared axes alone do not change a state."""
    spec = {"kind": "expr", "axes": AXES, "state": ["x"], "equations": {"x": "-x"}}
    assert compile_spec(spec).state_names == ("x",)
    assert compile_spec(spec | {"default_state_axes": None}).state_names == ("x",)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"default_state_axes": ["region"]}, "unknown axis 'region'"),
        ({"default_state_axes": ["age", "age"]}, "distinct axes"),
        ({"default_state_axes": []}, "distinct axes"),
        ({"default_state_axes": "age"}, "default_state_axes"),
        ({"axes": None}, "unknown axis 'age'"),
        ({"state_axes": {"S": ["age"]}}, "or state_axes"),
        ({"state": ["S__age_young", "I"]}, "written out for one coordinate of 'age'"),
        ({"state": ["S", "S[age,vax]"]}, "duplicate"),
    ],
)
def test_unclear_declarations_are_refused(
    changes: dict[str, Any], message: str
) -> None:
    """Each problem is named before any axis is given."""
    with pytest.raises(ValueError, match=message):
        compile_spec(SHORT | changes)
