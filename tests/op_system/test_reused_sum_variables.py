"""The name of a sum variable has no effect on the result (#432)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_system import compile_spec, dependency_structure

W = np.array([1.0, 2.0])
M = np.array([[3.0, 4.0], [5.0, 6.0]])
K = np.array([[0.5, 1.5], [2.5, 3.5]])
AXES: list[dict[str, Any]] = [
    {"name": "a", "coords": ["p", "q"]},
    {"name": "s", "coords": ["x", "y"]},
]


@pytest.mark.parametrize("variable", ["u", "v"])
def test_alias_in_a_sum_of_an_alias(variable: str) -> None:
    """Every cell of ``W`` got the same number."""
    compiled = compile_spec({
        "kind": "expr",
        "axes": AXES,
        "state": ["W[a]", "M[a, s]"],
        "aliases": {
            "h[a]": f"sum_over(M[a, s:{variable}], s={variable})",
            "hh[a]": "sum_over(h[a] * K[a:v, s:x], a=v)",
        },
        "equations": {"W[a]": "hh[a]", "M[a, s]": "0"},
    })
    derivative = compiled.eval_fn(0.0, np.concatenate([W, M.ravel()]), K=K)
    np.testing.assert_allclose(derivative[:2], M.sum(axis=1) * K[:, 0].sum())
    rows = dependency_structure(compiled).state
    assert rows is not None
    assert rows.rows[0] == (2, 3)
    assert rows.rows[1] == (4, 5)


@pytest.mark.parametrize("variable", ["u", "v"])
def test_propensity_of_an_alias_in_a_sum(variable: str) -> None:
    """The derivative was right, and the propensity was not."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": AXES,
        "state": ["W[a]", "M[a, s]", "Z"],
        "aliases": {"h[a]": f"sum_over(M[a, s:{variable}], s={variable})"},
        "transitions": [
            {
                "name": "r",
                "from": "W[a]",
                "to": "Z",
                "rate": "sum_over(h[a]*W[a:v], a=v)",
            }
        ],
    })
    expected = M.sum(axis=1) * W.sum() * W
    state = {"W": W, "M": M, "Z": np.array(0.0)}
    propensity = compiled.reactions[0].propensity_fn(0.0, state)
    np.testing.assert_allclose(np.asarray(propensity), expected)
    derivative = compiled.eval_fn(0.0, np.concatenate([W, M.ravel(), [0.0]]))
    np.testing.assert_allclose(derivative[:2], -expected)


def test_propensity_with_one_name_in_three_aliases() -> None:
    """A new name must differ from the new names of an inner alias."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": AXES,
        "state": ["W[a]", "M[a, s]", "Z"],
        "aliases": {
            "g[s]": "sum_over(M[a:v, s], a=v)",
            "h[a]": "sum_over(g[s:v] * M[a, s:v], s=v)",
            "hh[a]": "sum_over(h[a:v] * M[a, s:x], a=v)",
        },
        "transitions": [
            {
                "name": "r",
                "from": "W[a]",
                "to": "Z",
                "rate": "sum_over(hh[a:v]*h[a], a=v)",
            }
        ],
    })
    h = M @ M.sum(axis=0)
    expected = h.sum() * M[:, 0].sum() * h * W
    state = {"W": W, "M": M, "Z": np.array(0.0)}
    propensity = compiled.reactions[0].propensity_fn(0.0, state)
    np.testing.assert_allclose(np.asarray(propensity), expected)
    derivative = compiled.eval_fn(0.0, np.concatenate([W, M.ravel(), [0.0]]))
    np.testing.assert_allclose(derivative[:2], -expected)
