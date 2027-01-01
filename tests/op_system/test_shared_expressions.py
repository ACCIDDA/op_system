"""Expressions that two equations share are computed once (#436)."""

from __future__ import annotations

import numpy as np
import pytest

from op_system import compile_spec

S = np.array([3.0, 5.0])
I = np.array([1.0, 2.0])  # ruff: ignore[ambiguous-variable-name]
B = np.array([1.0, 10.0])
R = np.array([2.0, 7.0])
K = np.array([[1.0, 2.0], [3.0, 5.0]])


@pytest.mark.parametrize(
    ("equation", "expected"),
    [
        # The shared part reads the current cell, next to the summed one.
        ("sum_over((b[a]*S[a]+r[a])*K[a, a:v]*I[a:v], a=v)", (B * S + R) * (K @ I)),
        ("sum_over((b[a]*S[a]+r[a])*I[a:v], a=v)", (B * S + R) * I.sum()),
        # It is also read outside the sum.
        (
            "(b[a]*S[a]+r[a])*sum_over((b[a]*S[a]+r[a])*K[a:v, a], a=v)",
            (B * S + R) ** 2 * K.sum(axis=0),
        ),
    ],
)
def test_shared_expression_in_a_sum(equation: str, expected: np.ndarray) -> None:
    """The shared array was broadcast along the summed axis."""
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q"]}],
        "state": ["S[a]", "I[a]"],
        "equations": {"S[a]": "-(b[a]*S[a]+r[a])", "I[a]": equation},
    })
    result = compiled.eval_fn(0.0, np.concatenate([S, I]), b=B, r=R, K=K)
    np.testing.assert_allclose(result, np.concatenate([-(B * S + R), expected]))


def test_sum_is_shared_as_a_whole() -> None:
    """A sum over a further axis can be read by two equations."""
    force = "S[a]*sum_over((b[a]+r[a])*K[a, a:v]*I[a:v], a=v)"
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q"]}],
        "state": ["S[a]", "I[a]"],
        "equations": {"S[a]": f"-{force}", "I[a]": f"{force} - (b[a]+r[a])*I[a]"},
    })
    result = compiled.eval_fn(0.0, np.concatenate([S, I]), b=B, r=R, K=K)
    flow = S * (B + R) * (K @ I)
    np.testing.assert_allclose(result, np.concatenate([-flow, flow - (B + R) * I]))
