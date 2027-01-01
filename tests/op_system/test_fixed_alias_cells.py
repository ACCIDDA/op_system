"""Aliases that read a fixed coordinate next to the current cell."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_system import compile_spec
from op_system._errors import UnsupportedFeatureError
from op_system.specs import normalize_rhs

U = np.array([1.0, 2.0, 4.0])
M = np.arange(1.0, 7.0).reshape(3, 2)
K = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])


def _spec(aliases: dict[str, str], equation: str) -> dict[str, Any]:
    return {
        "kind": "expr",
        "axes": [
            {"name": "a", "coords": ["p", "q", "r"]},
            {"name": "s", "coords": ["x", "y"]},
        ],
        "state": ["U[a]", "M[a, s]"],
        "aliases": aliases,
        "equations": {"U[a]": equation, "M[a, s]": "0"},
    }


@pytest.mark.parametrize(
    ("aliases", "expected"),
    [
        # Every cell reads the cell p of h.
        (
            {"h[a]": "M[a, s:x]", "g[a]": "sum_over(h[a:p] * K[a:v, a:v], a=v)"},
            np.full(3, M[0, 0] * np.trace(K)),
        ),
        # The cells p and q next to the current one.
        (
            {
                "h[a]": "M[a, s:x]",
                "g[a]": "sum_over(h[a:q] * K[a:v, a:v], a=v) * M[a, s:y]",
            },
            M[1, 0] * np.trace(K) * M[:, 1],
        ),
        (
            {"g[a]": "sum_over(M[a:v, s:y] * K[a:v, a:v], a=v) * M[a, s:x] * U[a]"},
            (M[:, 1] * np.diag(K)).sum() * M[:, 0] * U,
        ),
    ],
)
def test_values_with_a_matrix_diagonal(
    aliases: dict[str, str], expected: np.ndarray[Any, Any]
) -> None:
    """The fixed cell was read as the current one."""
    compiled = compile_spec(_spec(aliases, "g[a]"))
    result = compiled.eval_fn(0.0, np.concatenate([U, M.ravel()]), K=K)
    np.testing.assert_allclose(result[:3], expected)


def test_written_aliases_name_their_cells() -> None:
    """Each cell of ``h`` was written as ``M[a, s:x] * K[a, a:p]``."""
    rhs = normalize_rhs(
        _spec(
            {"h[a]": "M[a, s:x] * K[a, a:p]", "g[a]": "sum_over(h[a:v] * U[a:v], a=v)"},
            "g[a]",
        )
    )
    assert rhs.aliases["h__a_q"] == "M__a_q__s_x * K[1, 0]"
    assert rhs.aliases["g__a_p"] == (
        "M__a_p__s_x * K[0, 0] * U__a_p + M__a_q__s_x * K[1, 0] * U__a_q"
        " + M__a_r__s_x * K[2, 0] * U__a_r"
    )


def test_history_next_to_a_matrix_diagonal_is_refused() -> None:
    """The signal was summed for the current cell, and the result was wrong."""
    signal = "convolve_history(M[a, s:x], kernel=gamma, window=3)"
    spec = _spec({"g[a]": f"sum_over({signal} * K[a, a], a=a)"}, "g[a]")
    with pytest.raises(UnsupportedFeatureError, match="could not build a plan"):
        compile_spec(spec)


def test_history_of_a_fixed_coordinate_next_to_a_matrix_diagonal() -> None:
    """Every cell records its own signal, so the sum does not matter."""
    signal = "convolve_history(M[a, s:x], kernel=gamma, window=3)"
    aliases = {"g[a]": f"{signal} * sum_over(K[a:v, a:v], a=v)"}
    compiled = compile_spec(_spec(aliases, "g[a]"))

    class Provider:
        """The history is three times the current signal."""

        @staticmethod
        def query(
            _id: object, body: np.ndarray[Any, Any], **_options: object
        ) -> np.ndarray[Any, Any]:
            return 3 * np.asarray(body)

    assert [r["signal_expr"] for r in compiled.history_requirements] == ["M[a, s:x]"]
    assert compiled.history_eval_fn is not None
    result = compiled.history_eval_fn(
        0.0, {"U": U, "M": M}, history_provider=Provider(), K=K
    )
    np.testing.assert_allclose(result["U"], 3 * M[:, 0] * np.trace(K))
