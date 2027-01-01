"""Coordinates that have the name of an axis (#426)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_system import compile_spec, normalize_rhs
from op_system._ir import parse_expr_to_ir, unparse_ir
from op_system._reduced_axes import bind_flow_axes
from op_system.dependencies import dependency_structure

_STATE = {
    "T": np.array([2.0, 3.0]),
    "U": np.array([5.0, 7.0, 11.0]),
    "W": np.array([13.0, 17.0, 19.0]),
    "M": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
    "Z": np.array(1.0),
}
_PARAMS = {"k": np.array([0.5, 1.5]), "m": np.arange(1.0, 7.0).reshape(3, 2)}


def _spec(
    labels: dict[str, str], transition: dict[str, str], aliases: dict[str, str]
) -> dict[str, Any]:
    """Write one model with the given names of the coordinates ``S0``, ``A1``, ...

    Returns:
        The specification.
    """

    def fill(text: str) -> str:
        for key, label in labels.items():
            text = text.replace(key, label)
        return text

    return {
        "kind": "transitions",
        "axes": [
            {"name": "s", "coords": [labels["S0"], labels["S1"]]},
            {"name": "a", "coords": [labels["A0"], labels["A1"], labels["A2"]]},
        ],
        "state": ["T[s]", "U[a]", "W[a]", "M[a, s]", "Z"],
        "aliases": {name: fill(body) for name, body in aliases.items()},
        "transitions": [{k: fill(v) for k, v in transition.items()}],
    }


_NEUTRAL = {"S0": "x", "S1": "y", "A0": "p", "A1": "q", "A2": "r"}
_ALIASES = {
    "f": "U[a:A1] + T[s:S1]",
    "g[s]": "M[a:A1, s] * k[s:S1]",
    "h[a]": "sum_over(M[a, s:v] * T[s:S1], s=v)",
}


@pytest.mark.parametrize(
    "names",
    [
        {"A1": "a"},
        {"A1": "s"},
        {"S1": "a"},
        {"S1": "s"},
        {"S1": "a", "A1": "s"},
        {"S1": "s", "A1": "a"},
    ],
    ids=str,
)
@pytest.mark.parametrize(
    "transition",
    [
        {"from": "W[a]", "to": "Z", "rate": "U[a:A1] * U[a]"},
        {"from": "T[s]", "to": "Z", "rate": "U[a:A1] * k[s]"},
        {"from": "W[a]", "to": "Z", "rate": "f * h[a]"},
        {"from": "T[s]", "to": "Z", "rate": "g[s] + T[s:S1]"},
        {"from": "M[a=A1, s]", "to": "T[s]", "rate": "g[s] * U[a:A1]"},
        {"from": "M[a, s]", "to": "U[a=A1]", "rate": "h[a] * m[a:A1, s]"},
        {"from": "W[a]", "to": "Z", "rate": "sum_over(f * k[s], s=s)"},
        {"from": "W[a]", "to": "Z", "rate": "sum_over(M[a:A1, s] * k[s], s=s)"},
        {"from": "M[s, a:i]", "to": "M[s, a:j]", "rate": "P[a:i, a:j] * T[s:S1]"},
    ],
    ids=lambda t: f"{t['from']}->{t['to']}:{t['rate']}",
)
def test_labels_do_not_change_a_model(
    names: dict[str, str], transition: dict[str, str]
) -> None:
    """A model gives the same numbers whatever its coordinates are called."""
    named = {**transition, "name": "flow"}
    params = {**_PARAMS, "P": np.arange(9.0).reshape(3, 3)}
    y = np.concatenate([np.ravel(value) for value in _STATE.values()])
    expected, actual = (
        compile_spec(_spec(labels, named, _ALIASES))
        for labels in (_NEUTRAL, {**_NEUTRAL, **names})
    )
    np.testing.assert_allclose(
        actual.eval_fn(0.0, y, **params), expected.eval_fn(0.0, y, **params)
    )
    for ours, neutral in zip(actual.reactions, expected.reactions, strict=True):
        np.testing.assert_allclose(
            np.asarray(ours.propensity_fn(0.0, _STATE, **params)),
            np.asarray(neutral.propensity_fn(0.0, _STATE, **params)),
        )
    assert dependency_structure(actual).status == dependency_structure(expected).status


def test_flow_reads_the_coordinate_and_not_the_summed_cell() -> None:
    """The inflow of ``Z`` is a sum over ``a``, but ``U[a:a]`` is one cell."""
    spec = {
        "kind": "transitions",
        "axes": [{"name": "a", "coords": ["p", "a"]}],
        "state": ["U[a]", "W[a]", "Z"],
        "transitions": [{"from": "W[a]", "to": "Z", "rate": "U[a:a]"}],
    }
    derivative = compile_spec(spec).eval_fn(0.0, np.array([3.0, 5.0, 1.0, 1.0, 0.0]))
    np.testing.assert_array_equal(derivative, [0.0, 0.0, -5.0, -5.0, 10.0])
    report = dependency_structure(compile_spec(spec))
    assert report.status == "reported"


def test_text_names_the_coordinate() -> None:
    """``U[a:a]`` was written as ``U[a]``, which is the current cell."""
    spec = {
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "a"]}],
        "state": ["U[a]"],
        "equations": {"U[a]": "U[a:a] - U[a]"},
    }
    assert normalize_rhs(spec).equations[0] == "U[a:a] - U__a_p"


def test_history_signals_of_coordinate_and_current_cell_differ() -> None:
    """``U[a:a]`` and ``U[a]`` are two signals. They were taken for one."""
    options = "kernel=gamma, window=3"
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "a"]}],
        "state": ["U[a]"],
        "equations": {
            "U[a]": f"convolve_history(U[a:a], {options})"
            f" - convolve_history(U[a], {options})"
        },
    })
    signals = [item["signal_expr"] for item in compiled.history_requirements]
    assert signals == ["U[a:a]", "U[a]"]


def test_flow_variable_is_a_new_name() -> None:
    """The variable of an added sum differs from every name in the flow."""
    body = parse_expr_to_ir(
        "a_flow * sum_over(W[a] * V[a:a_flow1], a=a_flow1) * W[a]", lower_helpers=True
    )
    bindings, bound = bind_flow_axes(body, ["a"], axis_coords={"a": ["a", "b"]})
    assert bindings == (("a", "a_flow2"),)
    assert unparse_ir(bound) == (
        "a_flow * sum_over(W[a:a_flow2] * V[a:a_flow1], a=a_flow1) * W[a:a_flow2]"
    )


def test_propensity_keeps_the_sum_of_an_alias() -> None:
    """The index of a reference does not replace the summed cell of ``a=a``."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": [{"name": "a", "coords": ["p", "q"]}],
        "state": ["U[a]", "W", "Z"],
        "aliases": {"h[a]": "sum_over(U[a], a=a)"},
        "transitions": [{"from": "W", "to": "Z", "rate": "h[a:p]", "name": "r"}],
    })
    state = {"U": np.array([2.0, 3.0]), "W": np.array(1.0), "Z": np.array(0.0)}
    propensity = compiled.reactions[0].propensity_fn(0.0, state)
    np.testing.assert_array_equal(np.asarray(propensity), 5.0)
    derivative = compiled.eval_fn(0.0, np.array([2.0, 3.0, 1.0, 0.0]))
    np.testing.assert_array_equal(derivative, [0.0, 0.0, -5.0, 5.0])


class _Provider:
    """Return the body times the window."""

    def __init__(self) -> None:
        self.ids: list[int] = []

    def query(self, signal_id: int, body: object, **options: object) -> object:
        """Return a value that shows the body."""
        self.ids.append(signal_id)
        return np.asarray(body) * options["window"]


_SIGNAL = "convolve_history({}, kernel=gamma, window=3)"


@pytest.mark.parametrize("label", ["q", "a"])
def test_history_in_a_summed_flow(label: str) -> None:
    """The inflow sums a signal over an axis that the target lacks."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": [{"name": "a", "coords": ["p", label]}],
        "state": ["U[a]", "W[a]", "Z"],
        "transitions": [
            {
                "from": "W[a]",
                "to": "Z",
                "rate": _SIGNAL.format("U[a] * k[a]"),
                "name": "r",
            }
        ],
    })
    assert compiled.history_eval_fn is not None
    result = compiled.history_eval_fn(
        0.0,
        {"U": np.array([3.0, 5.0]), "W": np.array([1.0, 2.0]), "Z": np.array(0.0)},
        history_provider=_Provider(),
        k=np.array([7.0, 11.0]),
    )
    np.testing.assert_array_equal(result["W"], [-63.0, -330.0])
    np.testing.assert_array_equal(result["Z"], 393.0)


@pytest.mark.parametrize("label", ["q", "a"])
@pytest.mark.parametrize(
    ("equation", "expected"),
    [
        (f"sum_over({_SIGNAL.format('U[a]')}, a=a)", 24.0),
        (f"sum_over(k[a:v] * {_SIGNAL.format('U[a:v]')}, a=v)", 39.0),
    ],
)
def test_history_in_a_sum(label: str, equation: str, expected: float) -> None:
    """A signal may read the summed cell, with any variable."""
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", label]}],
        "state": ["U[a]", "Z"],
        "equations": {"U[a]": "0", "Z": equation},
    })
    assert compiled.history_eval_fn is not None
    result = compiled.history_eval_fn(
        0.0,
        {"U": np.array([3.0, 5.0]), "Z": np.array(0.0)},
        history_provider=_Provider(),
        k=np.array([1.0, 2.0]),
    )
    np.testing.assert_array_equal(result["Z"], expected)


def test_history_of_summed_and_current_cell_differ() -> None:
    """``U[a:v]`` in a sum and ``U[a]`` outside it stay two signals."""
    provider = _Provider()
    summed, current = _SIGNAL.format("U[a:v]"), _SIGNAL.format("U[a]")
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q"]}],
        "state": ["U[a]"],
        "equations": {"U[a]": f"sum_over({summed}, a=v) + {current}"},
    })
    assert compiled.history_eval_fn is not None
    result = compiled.history_eval_fn(
        0.0, {"U": np.array([3.0, 5.0])}, history_provider=provider
    )
    np.testing.assert_array_equal(result["U"], [33.0, 39.0])
    assert sorted(provider.ids) == [0, 1]


@pytest.mark.parametrize("alias", ["i", "a_flow"])
def test_flow_variable_differs_from_a_routing_alias(alias: str) -> None:
    """The source alias of a routed axis may have any name."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": [
            {"name": "s", "coords": ["x", "y"]},
            {"name": "a", "coords": ["p", "a"]},
        ],
        "state": ["M[a, s]", "N[a, s]"],
        "transitions": [
            {
                "from": f"M[a=a, s:{alias}]",
                "to": "N[a=p, s:j]",
                "rate": f"P[s:{alias}, s:j]",
                "name": "r",
            }
        ],
    })
    derivative = compiled.eval_fn(
        0.0, np.arange(1.0, 9.0), P=np.array([[1.0, 2.0], [3.0, 4.0]])
    )
    np.testing.assert_array_equal(
        derivative, [0.0, 0.0, -9.0, -28.0, 15.0, 22.0, 0.0, 0.0]
    )


def test_coordinate_shift_keeps_the_sum_of_its_rate() -> None:
    """Every cell leaves at the summed rate, also with a rate ``a=a``."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": [{"name": "a", "coords": ["p", "q", "r"]}],
        "state": ["U[a]"],
        "transitions": [
            {
                "name": "shift",
                "coord_shift": {
                    "axis": "a",
                    "step": 1,
                    "rate": "sum_over(k[a], a=a)",
                    "boundary": "absorb",
                },
                "apply_to": ["U"],
            }
        ],
    })
    derivative = compiled.eval_fn(
        0.0, np.array([1.0, 10.0, 100.0]), k=np.array([2.0, 3.0, 5.0])
    )
    np.testing.assert_array_equal(derivative, [-10.0, -90.0, -900.0])
