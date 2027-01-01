"""Sums over some coordinates, and over the diagonal of a matrix."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_system import CompiledRhs, compile_spec

U = np.array([1.0, 2.0, 4.0])
B = np.array([2.0, 3.0, 5.0])
K = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])


def _compile(equation: str, **aliases: str) -> CompiledRhs:
    return compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q", "r"]}],
        "state": ["U[a]"],
        "aliases": {name.replace("_a", "[a]"): text for name, text in aliases.items()},
        "equations": {"U[a]": equation},
    })


@pytest.mark.parametrize(
    ("aliases", "expected"),
    [
        ({"h": "sum_over(b[a:v] * K[a:v, a:v], a=v)"}, B @ np.diag(K)),
        ({"h_a": "sum_over(b[a:v] * K[a:v, a:v], a=v) * b[a]"}, B @ np.diag(K) * B),
        ({"h_a": "sum_over(K[a:v, a:v] * b[a:q], a=v) * U[a]"}, 3 * np.trace(K) * U),
    ],
)
def test_parameter_next_to_a_matrix_diagonal(
    aliases: dict[str, str], expected: float | np.ndarray[Any, Any]
) -> None:
    """The evaluation looked for a parameter ``b__a_p``."""
    compiled = _compile("h[a]" if "h_a" in aliases else "h", **aliases)
    result = compiled.eval_fn(0.0, U, b=B, K=K)
    np.testing.assert_allclose(result, expected * np.ones(3))


@pytest.mark.parametrize(
    ("aliases", "expected"),
    [
        ({"h_a": "b__a_p * U[a] + b[a]"}, 100 * U + B),
        ({"h_a": "sum_over(b__a_p * b[a:v] * K[a:v, a:v], a=v)"}, 100 * B @ np.diag(K)),
    ],
)
def test_parameter_with_the_name_of_a_cell(
    aliases: dict[str, str], expected: float | np.ndarray[Any, Any]
) -> None:
    """``b__a_p`` is a parameter of its own next to the array ``b``."""
    compiled = _compile("h[a]", **aliases)
    result = compiled.eval_fn(0.0, U, b=B, K=K, b__a_p=100.0)
    np.testing.assert_allclose(result, expected * np.ones(3))


@pytest.mark.parametrize("library", ["numpy", "jax.numpy"])
def test_filtered_sum_for_each_array_library(library: str) -> None:
    """JAX does not select coordinates with a list."""
    xp = pytest.importorskip(library)
    compiled = _compile("sum_over(U[a] * K[a, a:v], a=v in [p, r])")
    result = compiled.eval_fn(0.0, xp.asarray(U), K=xp.asarray(K))
    np.testing.assert_allclose(result, U * (K[:, 0] + K[:, 2]), rtol=1e-6)
