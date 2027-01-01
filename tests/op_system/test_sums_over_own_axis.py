"""Sums over an axis whose body also reads the current cell of that axis."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pytest

from op_system import compile_spec, normalize_rhs
from op_system._ir import parse_expr_to_ir, unparse_ir

COORDS = {"s": ("x", "y", "z"), "i": ("p", "q")}
S = np.array([2.0, 3.0, 5.0])
X = np.arange(1.0, 7.0).reshape(3, 2)
K = np.array([0.5, 0.25, 2.0])
W = np.arange(1.0, 10.0).reshape(3, 3)
G = 1.5
N = range(3)

# Each expected value is written out for the current cell ``s``.
CASES: dict[str, Any] = {
    "sum_over(k[s]*S[s:u], s=u)": lambda s: sum(K[s] * S[u] for u in N),
    "sum_over(S[s]*S[s:u], s=u)": lambda s: sum(S[s] * S[u] for u in N),
    "sum_over(S[s] + S[s:u], s=u)": lambda s: sum(S[s] + S[u] for u in N),
    "sum_over(w[s,s:u]*S[s:u], s=u)": lambda s: sum(W[s, u] * S[u] for u in N),
    "sum_over(w[s:u,s]*k[s:u], s=u)": lambda s: sum(W[u, s] * K[u] for u in N),
    "sum_over(g, s=u)": lambda _: 3 * G,
    "sum_over(k[s], s=u)": lambda s: 3 * K[s],
    "sum_over(k[s], i=j)": lambda s: 2 * K[s],
    "sum_over(g, s=u, i=j)": lambda _: 6 * G,
    "apply_along(k[s]*X[s:u,i:j], s=u, i=j, kernel=sum)": lambda s: K[s] * X.sum(),
    "sum_over(k[s]*sum_over(w[s:u,s:v]*S[s:v], s=v), s=u)": lambda s: sum(
        K[s] * W[u, v] * S[v] for u in N for v in N
    ),
    "sum_over(sum_over(w[s:u,s:v]*w[s:u,s]*S[s:v], s=v), s=u)": lambda s: sum(
        W[u, v] * W[u, s] * S[v] for u in N for v in N
    ),
    "g - sum_over(S[s:u] - k[s], s=u)": lambda s: G - sum(S[u] - K[s] for u in N),
}


def _spec(**blocks: object) -> dict[str, Any]:
    axes = [{"name": name, "coords": list(c)} for name, c in COORDS.items()]
    return {"axes": axes, "state": ["S[s]", "X[s, i]", "D"], **blocks}


def _parameters(text: str) -> dict[str, Any]:
    known = {"k[": ("k", K), "w[": ("w", W), "g": ("g", G)}
    return {name: value for mark, (name, value) in known.items() if mark in text}


@pytest.mark.parametrize("through_alias", [False, True])
@pytest.mark.parametrize("text", CASES)
def test_sum_reads_the_current_cell(text: str, *, through_alias: bool) -> None:
    """The compiled and the normalized equation agree with a sum by hand."""
    expected = [CASES[text](s) for s in N]
    spec = _spec(
        kind="expr",
        aliases={"f[s]": text} if through_alias else {},
        equations={"S[s]": "f[s]" if through_alias else text, "X[s, i]": "0", "D": "0"},
    )
    y = np.concatenate([S, X.ravel(), [0.0]])
    parameters = _parameters(text)
    result = np.asarray(compile_spec(spec).eval_fn(0.0, y, **parameters))
    np.testing.assert_allclose(result[:3], expected)

    if "w[s:u,s:v]" in text:
        return  # The text names a cell of a matrix that two sums select (#418).
    rhs = normalize_rhs(spec)
    names = dict(zip(rhs.state_names, y, strict=True)) | parameters
    names |= {f"k__s_{c}": value for c, value in zip(COORDS["s"], K, strict=True)}
    written = [eval(rhs.equations[s], {}, names) for s in N]  # ruff: ignore[suspicious-eval-usage] - our own text
    np.testing.assert_allclose(written, expected)


@pytest.mark.parametrize("through_alias", [False, True])
@pytest.mark.parametrize("text", CASES)
def test_flow_and_propensity_read_the_current_cell(
    text: str, *, through_alias: bool
) -> None:
    """The flow of a transition and its published propensity agree."""
    flow = [CASES[text](s) * S[s] for s in N]
    rate = "f[s]" if through_alias else text
    spec = _spec(
        kind="transitions",
        aliases={"f[s]": text} if through_alias else {},
        transitions=[{"name": "out", "from": "S[s]", "to": "D", "rate": rate}],
    )
    compiled = compile_spec(spec)
    y = np.concatenate([S, X.ravel(), [0.0]])
    parameters = _parameters(text)
    result = np.asarray(compiled.eval_fn(0.0, y, **parameters))
    np.testing.assert_allclose(result[:3], np.negative(flow))
    np.testing.assert_allclose(result[-1], sum(flow))
    state = {"S": S, "X": X, "D": np.array(0.0)}
    propensity = compiled.reactions[0].propensity_fn(0.0, state, **parameters)
    np.testing.assert_allclose(np.asarray(propensity), flow)


def test_filtered_and_weighted_sums_count_each_coordinate() -> None:
    """A constant body is added once per selected coordinate, or by its weight."""
    spec: dict[str, Any] = {
        "kind": "expr",
        "axes": [
            {"name": "s", "coords": ["x", "y", "z"]},
            {"name": "z", "type": "continuous", "coords": [0.0, 1.0, 3.0]},
        ],
        "state": ["A", "B", "S[s]"],
        "equations": {
            "A": "sum_over(g, s=u in [x, z])",
            "B": "integrate_over(g, z=v)",
            "S[s]": "sum_over(k[s], s=u in [x, z])",
        },
    }
    result = compile_spec(spec).eval_fn(0.0, np.zeros(5), g=G, k=K)
    np.testing.assert_allclose(result, [2 * G, 3 * G, *(2 * K)])


def test_alias_of_two_axes_sums_over_one_of_them() -> None:
    """The axis that is not summed stays symbolic until each cell is written."""
    spec = _spec(
        kind="expr",
        aliases={"f[s, i]": "sum_over(w[s,s:u]*X[s:u, i], s=u)"},
        equations={"X[s, i]": "f[s, i]", "S[s]": "0", "D": "0"},
    )
    rhs = normalize_rhs(spec)
    for (row, s), i in product(enumerate(COORDS["s"]), COORDS["i"]):
        assert rhs.aliases[f"f__s_{s}__i_{i}"] == " + ".join(
            f"w[{row}, {column}] * X__s_{u}__i_{i}"
            for column, u in enumerate(COORDS["s"])
        )


@pytest.mark.parametrize(
    "text", ["a - (b + c)", "a / (b * c)", "a - (b - c)", "a - b * c", "a % (b * c)"]
)
def test_rendered_text_keeps_the_grouping(text: str) -> None:
    """An operand of equal precedence on the right needs parentheses."""
    rendered = unparse_ir(parse_expr_to_ir(text))
    assert rendered == text
