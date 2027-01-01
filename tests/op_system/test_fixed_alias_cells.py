"""Aliases that read a fixed coordinate next to the current cell."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_system import compile_spec
from op_system.specs import normalize_rhs

U = np.array([1.0, 2.0, 4.0])
M = np.arange(1.0, 7.0).reshape(3, 2)
B = np.array([2.0, 3.0, 5.0])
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


class _Provider:
    """The history is three times the current signal."""

    def query(  # ruff: ignore[no-self-use]
        self, signal_id: int, body: object, **options: object
    ) -> object:
        del signal_id, options
        return 3 * np.asarray(body)


@pytest.mark.parametrize(
    ("alias", "signals", "expected"),
    [
        # The sum is over the signals of all cells, not over the current one.
        (
            "sum_over({a} * K[a, a], a=a)",
            ["M[a:p, s:x]", "M[a:q, s:x]", "M[a:r, s:x]"],
            np.full(3, 3 * M[:, 0] @ np.diag(K)),
        ),
        (
            "sum_over({v} * K[a:v, a:v], a=v)",
            ["M[a:p, s:x]", "M[a:q, s:x]", "M[a:r, s:x]"],
            np.full(3, 3 * M[:, 0] @ np.diag(K)),
        ),
        # Every cell has its own signal.
        (
            "{a} * sum_over(K[a:v, a:v], a=v)",
            ["M[a, s:x]"],
            3 * M[:, 0] * np.trace(K),
        ),
        # Every cell reads the signal of the cell q.
        (
            "{q} * sum_over(K[a:v, a:v], a=v) * U[a]",
            ["M[a:q, s:x]"],
            3 * M[1, 0] * np.trace(K) * U,
        ),
        (
            "sum_over({b} * K[a:v, a:v], a=v)",
            ["b[a:q]"],
            np.full(3, 3 * B[1] * np.trace(K)),
        ),
    ],
)
def test_history_next_to_a_matrix_diagonal(
    alias: str, signals: list[str], expected: np.ndarray[Any, Any]
) -> None:
    """The sum read the signal of the current cell in every term."""
    history = "convolve_history({}, kernel=gamma, window=3)"
    text = alias.format(
        a=history.format("M[a, s:x]"),
        v=history.format("M[a:v, s:x]"),
        q=history.format("M[a:q, s:x]"),
        b=history.format("b[a:q]"),
    )
    compiled = compile_spec(_spec({"g[a]": text}, "g[a]"))
    assert [r["signal_expr"] for r in compiled.history_requirements] == signals
    assert compiled.history_eval_fn is not None
    result = compiled.history_eval_fn(
        0.0, {"U": U, "M": M}, history_provider=_Provider(), K=K, b=B
    )
    np.testing.assert_allclose(result["U"], expected)
