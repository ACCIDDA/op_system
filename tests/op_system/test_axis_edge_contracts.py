"""Public axis boundary contracts uncovered by the readiness inventory."""

import re

import numpy as np
import pytest

from op_system import compile_spec
from op_system._errors import InvalidRhsSpecError
from op_system.specs import normalize_rhs


@pytest.mark.parametrize("axis_type", ["categorical", "ordinal", "continuous"])
def test_empty_coordinate_list_is_rejected(axis_type: str) -> None:
    """An explicitly empty coordinate domain cannot silently erase a state."""
    with pytest.raises(ValueError, match="coords must be a non-empty list"):
        normalize_rhs({
            "kind": "expr",
            "axes": [{"name": "age", "type": axis_type, "coords": []}],
            "state": ["S[age]"],
            "equations": {"S[age]": "-S[age]"},
        })


def test_no_axes_retains_scalar_model() -> None:
    """An empty axis declaration is valid for scalar compartments."""
    compiled = compile_spec({
        "kind": "expr",
        "axes": [],
        "state": ["S"],
        "equations": {"S": "-2 * S"},
    })
    np.testing.assert_array_equal(compiled.eval_fn(0.0, np.asarray([3.0])), [-6.0])


@pytest.mark.parametrize(
    ("selectors", "detail"),
    [
        ({"to": "R[agee]"}, "transitions[1].to references unknown axis 'agee'"),
        ({"from": "S[agee]"}, "transitions[1].from references unknown axis 'agee'"),
        (
            {"from": None, "to": "R[agee]"},
            "transitions[1].to references unknown axis 'agee'",
        ),
        (
            {"from": "S[agee:s]", "to": "S[agee:t]", "rate": "K[agee:s, agee:t]"},
            "transitions[1]: unknown routed axis 'agee'",
        ),
        (
            {
                "from": "S[agee, age:s]",
                "to": "S[agee, age:t]",
                "rate": "K[age:s, age:t]",
            },
            "transitions[1].from references unknown axis 'agee'",
        ),
    ],
)
def test_undefined_axis_in_a_transition_selector(
    selectors: dict[str, object], detail: str
) -> None:
    """The error names the transition and the axis, not a bare ``KeyError``."""
    transition: dict[str, object] = {"from": "S[age]", "to": "R[age]", "rate": "g"}
    spec = {
        "kind": "transitions",
        "axes": [{"name": "age", "coords": ["y", "o"]}],
        "state": ["S[age]", "R[age]"],
        "transitions": [transition, transition | selectors],
    }
    with pytest.raises(InvalidRhsSpecError, match=re.escape(detail)):
        normalize_rhs(spec)


_TWO_AXES = [
    {"name": "age", "coords": ["y", "o"]},
    {"name": "loc", "coords": ["a", "b"]},
]


@pytest.mark.parametrize("name", [None, "infection"])
@pytest.mark.parametrize(
    ("selector", "detail"),
    [
        ("S[zz]", "references unknown axis 'zz'"),
        ("S[zz=y]", "references unknown axis 'zz'"),
        ("Q[age]", "has unknown state base 'Q'"),
        ("S", "must select axes ('age',) in declaration order"),
        ("S[loc]", "must select axes ('age',) in declaration order"),
        ("S[age=x]", "pins unknown coordinate age=x"),
    ],
)
def test_invalid_reactant_selector(
    selector: str, detail: str, name: str | None
) -> None:
    """A reactant is checked whether or not its transition has a name."""
    transition: dict[str, object] = {
        "from": "S[age]",
        "to": "R[age]",
        "rate": "g",
        "reactants": [{"state": "S[age]", "order": 1}, {"state": selector, "order": 1}],
    }
    if name is not None:
        transition["name"] = name
    spec = {
        "kind": "transitions",
        "axes": _TWO_AXES,
        "state": ["S[age]", "R[age]"],
        "transitions": [transition],
    }
    message = f"transitions[0] reactant state {selector!r} {detail}"
    with pytest.raises(InvalidRhsSpecError, match=re.escape(message)):
        normalize_rhs(spec)


@pytest.mark.parametrize(
    ("selectors", "detail"),
    [
        ({"from": "Q[age:s]"}, "transitions[0].from='Q[age:s]' not in state"),
        ({"to": "Q[age:t]"}, "transitions[0].to='Q[age:t]' not in state"),
        (
            {"from": "S", "rate": "K[age:t]"},
            "transitions[0].from='S' must select axes ('age',) of state 'S'",
        ),
        (
            {"from": "P[age:s, loc=c]", "to": "P[age:t, loc=a]"},
            "transitions[0].from='P[age:s, loc=c]' pins unknown coordinate loc=c",
        ),
        (
            {"from": "S[zz=a, age:s]", "to": "S[zz=a, age:t]"},
            "transitions[0].from='S[zz=a, age:s]' must select axes ('age',)",
        ),
        # Adding the flow to every location would move it more than once.
        (
            {"to": "P[age:t]"},
            "transitions[0].to='P[age:t]' must select axes ('age', 'loc') of state 'P'",
        ),
    ],
)
def test_invalid_state_in_a_routing_transition(
    selectors: dict[str, object], detail: str
) -> None:
    """A routing selector must match a declared state and all of its axes."""
    spec = {
        "kind": "transitions",
        "axes": _TWO_AXES,
        "state": ["S[age]", "P[age, loc]"],
        "transitions": [
            {"from": "S[age:s]", "to": "S[age:t]", "rate": "K[age:s, age:t]"}
            | selectors
        ],
    }
    with pytest.raises(InvalidRhsSpecError, match=re.escape(detail)):
        normalize_rhs(spec)


@pytest.mark.parametrize(
    ("source", "rate"), [("S[age{}s]", "K[age:s, age:t]"), ("C", "K[age:t]")]
)
def test_spaces_around_the_colon_of_a_routed_axis(source: str, rate: str) -> None:
    """``axis : alias`` means the same as ``axis:alias``."""
    results = []
    for colon in (":", " :", ": ", " : "):
        compiled = compile_spec({
            "kind": "transitions",
            "axes": [_TWO_AXES[0]],
            "state": ["S[age]", "C"],
            "transitions": [
                {"from": source.format(colon), "to": f"S[age{colon}t]", "rate": rate}
            ],
        })
        rates = np.asarray([0.1, 0.2] if source == "C" else [[0.1, 0.2], [0.3, 0.4]])
        results.append(compiled.eval_fn(0.0, np.asarray([2.0, 3.0, 4.0]), K=rates))
    np.testing.assert_allclose(np.sum(results[0]), 0.0, atol=1e-12)
    for result in results[1:]:
        np.testing.assert_array_equal(result, results[0])


_PINS = ["loc", "loc=a", "loc=b"]


@pytest.mark.parametrize(
    ("source", "target"), [("loc=a", "loc"), ("loc", "loc=a"), ("loc", "loc")]
)
def test_a_pin_on_a_single_coordinate_is_the_whole_axis(
    source: str, target: str
) -> None:
    """Pinning the only coordinate selects the same cells as leaving it free."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": [_TWO_AXES[0], {"name": "loc", "coords": ["a"]}],
        "state": ["S[age, loc]", "P[age, loc]"],
        "transitions": [
            {
                "from": f"S[age:s, {source}]",
                "to": f"P[age:t, {target}]",
                "rate": "K[age:s, age:t]",
            }
        ],
    })
    change = compiled.eval_fn(
        0.0, np.arange(1.0, 5.0), K=np.asarray([[0.1, 0.2], [0.3, 0.4]])
    )
    np.testing.assert_allclose(change, [-0.3, -1.4, 0.7, 1.0])


@pytest.mark.parametrize("name", [None, "move"])
@pytest.mark.parametrize("target", _PINS)
@pytest.mark.parametrize("source", _PINS)
@pytest.mark.parametrize("fanout", [False, True])
def test_routing_conserves_the_total_or_is_rejected(
    source: str, target: str, name: str | None, *, fanout: bool
) -> None:
    """An axis pinned on one side only would repeat or lose part of the flow."""
    transition: dict[str, object] = {
        "from": f"C[{source}]" if fanout else f"S[age:s, {source}]",
        "to": f"P[age:t, {target}]",
        "rate": "K[age:t]" if fanout else "K[age:s, age:t]",
    }
    if name is not None:
        transition["name"] = name
    spec: dict[str, object] = {
        "kind": "transitions",
        "axes": _TWO_AXES,
        "state": ["S[age, loc]", "P[age, loc]", "C[loc]"],
        "transitions": [transition],
    }
    if ("=" in source) != ("=" in target):
        with pytest.raises(InvalidRhsSpecError, match="must pin 'loc' on both"):
            normalize_rhs(spec)
        return
    rates = np.asarray([0.1, 0.2] if fanout else [[0.1, 0.2], [0.3, 0.4]])
    change = compile_spec(spec).eval_fn(0.0, np.arange(1.0, 11.0), K=rates)
    assert np.any(change)
    np.testing.assert_allclose(np.sum(change), 0.0, atol=1e-12)
