"""Sums over an axis whose body also reads the current cell of that axis."""

from __future__ import annotations

import copy
from itertools import product
from typing import Any

import numpy as np
import pytest

from op_system import compile_rhs, compile_spec, normalize_rhs
from op_system._ir import parse_expr_to_ir, unparse_ir
from op_system._normalize_ir import _LazyAliases
from op_system._reduced_axes import bind_reduced_axes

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
    # Variables named like an axis, a coordinate, or the variable of another sum.
    "sum_over(sum_over(X[s, i], i=i), s=s)": lambda _: X.sum(),
    "sum_over(sum_over(X[s, i], i=u), s=u)": lambda s: 3 * X[s].sum(),
    "sum_over(sum_over(S[s]*S[s:u], s=u), s=u)": lambda s: 3 * S[s] * S.sum(),
    "sum_over(k[s]*S[s:x], s=x)": lambda s: K[s] * S.sum(),
    "sum_over(sum_over(S[s:x]*w[s:u,s:x], s=u), s=x)": lambda _: sum(
        S[v] * W[u, v] for u in N for v in N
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

    rhs = normalize_rhs(spec)
    names = dict(zip(rhs.state_names, y, strict=True)) | parameters
    names |= {f"k__s_{c}": value for c, value in zip(COORDS["s"], K, strict=True)}
    written = [eval(rhs.equations[s], {}, names) for s in N]  # ruff: ignore[suspicious-eval-usage] - our own text
    np.testing.assert_allclose(written, expected)


# Sums over an axis ``i`` that the result ``S[s]`` does not have.
OTHER_AXIS: dict[str, Any] = {
    "sum_over(X[s, i], i=j)": lambda s: X[s].sum(),
    "sum_over(X[s, i]*sum_over(X[s, i], i=j), i=v)": lambda s: X[s].sum() ** 2,
    "sum_over(X[s, i:v]*sum_over(X[s, i], i=i), i=v)": lambda s: X[s].sum() ** 2,
    "sum_over(sum_over(X[s, i:v]*X[s, i], i=i), i=v)": lambda s: X[s].sum() ** 2,
    "sum_over(S[s]*X[s:u, i], s=u, i=j)": lambda s: S[s] * X.sum(),
}


@pytest.mark.parametrize("kind", ["expr", "alias", "transitions"])
@pytest.mark.parametrize("text", OTHER_AXIS)
def test_bare_axis_outside_the_result_is_summed(text: str, kind: str) -> None:
    """The innermost sum over the axis reads it, and a flow is added once."""
    if kind == "transitions":
        blocks: dict[str, Any] = {
            "transitions": [{"from": "S[s]", "to": "D", "rate": text}]
        }
        expected = [-OTHER_AXIS[text](s) * S[s] for s in N]
    else:
        alias = kind == "alias"
        blocks = {
            "aliases": {"f[s]": text} if alias else {},
            "equations": {"S[s]": "f[s]" if alias else text, "X[s, i]": "0", "D": "0"},
        }
        expected = [OTHER_AXIS[text](s) for s in N]
    spec = _spec(kind="transitions" if kind == "transitions" else "expr", **blocks)
    result = compile_spec(spec).eval_fn(0.0, np.concatenate([S, X.ravel(), [0.0]]))
    np.testing.assert_allclose(np.asarray(result)[:3], expected)


@pytest.mark.parametrize("kind", ["equation", "alias", "rate"])
@pytest.mark.parametrize("declared", ["s, i", "i, s"])
@pytest.mark.parametrize("read", ["X[s, i:j]", "X[i:j, s]"])
def test_references_take_the_declared_axis_order(
    declared: str, read: str, kind: str
) -> None:
    """Names of cells have the order of the declaration, not of the axes block."""
    total = f"sum_over({read}, i=j)"
    spec = _spec(kind="expr", equations={"S[s]": total, f"X[{declared}]": "0"})
    if kind == "alias":
        spec["aliases"] = {"f[s]": total}
        spec["equations"]["S[s]"] = "f[s]"
    if kind == "rate":
        flow = {"from": "S[s]", "to": "S[s=x]", "rate": total}
        spec = _spec(kind="transitions", transitions=[flow])
    spec["state"] = ["S[s]", f"X[{declared}]"]
    rhs = normalize_rhs(spec)
    assert rhs.param_names == ()
    values = X if declared == "s, i" else X.T
    result = compile_rhs(rhs).eval_fn(0.0, np.concatenate([S, values.ravel()]))
    expected = X.sum(axis=1)
    if kind == "rate":
        expected = -expected * S
        expected[0] -= expected.sum()
    np.testing.assert_allclose(np.asarray(result)[:3], expected)
    if kind != "rate":
        cells = (
            ("s_y__i_p", "s_y__i_q") if declared == "s, i" else ("i_p__s_y", "i_q__s_y")
        )
        assert rhs.equations[1] == f"X__{cells[0]} + X__{cells[1]}"


@pytest.mark.parametrize(
    ("source", "target", "rate", "expected"),
    [
        ("S[s=x]", "S[s=y]", "sum_over(S[s], s=u)", [-20.0, 20.0, 0.0]),
        ("D", "S[s=y]", "sum_over(S[s], s=u)", [0.0, 70.0, 0.0]),
        ("S[s=x]", "S[s]", "sum_over(S[s:u]*S[s], s=u)", [-160.0, 60.0, 100.0]),
        ("D", "S[s]", "sum_over(S[s], s=y)", [42.0, 63.0, 105.0]),
    ],
)
def test_sums_in_pinned_flows(
    source: str, target: str, rate: str, expected: list[float]
) -> None:
    """An axis pinned on both sides has no current cell, and a wildcard has one."""
    spec = _spec(
        kind="transitions",
        transitions=[{"from": source, "to": target, "rate": rate}],
    )
    y = np.concatenate([S, X.ravel(), [7.0]])
    result = np.asarray(compile_spec(spec).eval_fn(0.0, y))
    np.testing.assert_allclose(result[:3], expected)
    np.testing.assert_allclose(result.sum(), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("text", "scalar", "factor"),
    [
        ("sum_over(S[s:x]*x, s=x)", "x", S.sum()),
        ("sum_over(S[s:p]*p, s=p)", "p", S.sum()),
        ("sum_over(sum_over(X[s, i]*i, i=i), s=s)", "i", X.sum()),
        ("sum_over(S[s:u]*sum_over(S[s:u]*u, s=u), s=u)", "u", S.sum() ** 2),
    ],
)
@pytest.mark.parametrize("kind", ["parameter", "state", "alias"])
def test_scalars_keep_their_name(
    text: str, scalar: str, factor: float, kind: str
) -> None:
    """A parameter, state or alias may share the name of a renamed variable."""
    spec = _spec(kind="expr", equations={"S[s]": text, "X[s, i]": "0", "D": "s_sum1"})
    y = [*S, *X.ravel(), 0.0]
    if kind == "state":
        spec["state"] = [*spec["state"], scalar]
        spec["equations"][scalar] = "0"
        y.append(G)
    if kind == "alias":
        spec["aliases"] = {scalar: "2*g"}
    given = {"parameter": {scalar: G}, "state": {}, "alias": {"g": G / 2}}[kind]
    result = compile_spec(spec).eval_fn(0.0, np.array(y), s_sum1=9.0, **given)
    np.testing.assert_allclose(np.asarray(result)[:3], G * factor)


def test_new_variable_names_are_unused() -> None:
    """A renamed variable does not take a name that the expression has."""
    text = "sum_over(sum_over(U[i:i_sum1], i=i)*U[i], i=i_sum1)"
    ir = bind_reduced_axes(
        parse_expr_to_ir(text, lower_helpers=True),
        result_axes=["s"],
        axis_coords=COORDS,
    )
    assert unparse_ir(ir) == (
        "sum_over(sum_over(U[i:i_sum1], i=i_sum2) * U[i:i_sum1], i=i_sum1)"
    )


@pytest.mark.parametrize(
    "aliases",
    [
        {"f[s]": "sum_over(f[s:u], s=u)"},
        {"f[s]": "S[s]", "h[s]": "sum_over(h[s:u]*S[s], s=u)"},
        {"f[s]": "sum_over(h[s:u], s=u)", "h[s]": "f[s] + 1"},
    ],
)
def test_circular_aliases_end(aliases: dict[str, str]) -> None:
    """Aliases that refer to each other inside a sum are not expanded for ever."""
    equations = {"S[s]": "f[s]", "X[s, i]": "0", "D": "0"}
    rhs = normalize_rhs(_spec(kind="expr", aliases=aliases, equations=equations))
    assert set(rhs.aliases) == set(rhs.aliases_ir)
    assert all(rhs.aliases.values())


def test_cells_of_one_alias_may_refer_to_each_other() -> None:
    """Only a circle between single cells is a circle."""
    aliases = {"f[s=x]": "S[s]", "f[s=y]": "2*f__s_x", "f[s=z]": "2*f__s_y"}
    equations = {"S[s]": "f[s]", "X[s, i]": "0", "D": "0"}
    rhs = normalize_rhs(_spec(kind="expr", aliases=aliases, equations=equations))
    assert rhs.equations[2] == "2 * 2 * S__s_x"


def test_equation_and_alias_of_one_cell() -> None:
    """A bare axis is summed there, unless the expression needs the current cell."""
    spec: dict[str, Any] = {
        "kind": "expr",
        "axes": [{"name": "s", "coords": ["x", "y"]}],
        "state": ["S[s]"],
        "aliases": {"f[s=y]": "sum_over(S[s], s=u)"},
        "equations": {
            "S__s_x": "sum_over(w[s, s:u]*S[s:u], s=u)",
            "S__s_y": "f__s_y",
        },
    }
    texts = normalize_rhs(spec).equations
    assert list(texts) == ["w[0, 0] * S__s_x + w[0, 1] * S__s_y", "S__s_x + S__s_y"]


class _Doubled:
    """History provider whose convolution is twice the signal."""

    def query(self, signal_id: int, body: object, **options: object) -> object:
        del self, signal_id, options
        return 2.0 * np.asarray(body)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sum_over(convolve_history(S[s], kernel=h, window=3)*S[s:u], s=u)", 20 * S),
        ("convolve_history(sum_over(S[s]*S[s:u], s=u), kernel=h, window=3)", 20 * S),
    ],
)
def test_history_inside_and_around_a_sum(text: str, expected: Any) -> None:  # ruff: ignore[any-type]
    """The body of a history operator can read the current cell too."""
    spec = _spec(kind="expr", equations={"S[s]": text, "X[s, i]": "0", "D": "0"})
    state = {"S": S, "X": X, "D": np.array(0.0)}
    compiled = compile_spec(spec)
    assert compiled.history_eval_fn is not None
    result = compiled.history_eval_fn(0.0, state, history_provider=_Doubled())
    np.testing.assert_allclose(result["S"], expected)


def test_text_of_a_rate_keeps_the_current_cell() -> None:
    """The flow is written for the template, with the summed cells resolved."""
    spec = _spec(
        kind="transitions",
        transitions=[
            {"from": "S[s]", "to": "D", "rate": "sum_over(w[s, s:u]*k[s], s=u)"}
        ],
    )
    terms = " + ".join(f"w[s, s:{u}] * k[s]" for u in COORDS["s"])
    assert normalize_rhs(spec).equations[0] == f"-(({terms}) * S[s])"


def test_alias_cells_are_built_when_read() -> None:
    """Writing out every cell of a matrix product costs more than the rest."""
    spec = _spec(
        kind="expr",
        aliases={"f[s]": "sum_over(w[s, s:u]*S[s:u], s=u)", "g[s]": "2*f[s]"},
        equations={"S[s]": "g[s]", "X[s, i]": "0", "D": "0"},
    )
    aliases = normalize_rhs(spec).aliases_ir
    assert isinstance(aliases, _LazyAliases)
    assert aliases.acyclic
    compile_rhs(normalize_rhs(spec))
    assert list(aliases) == [f"{name}__s_{c}" for name in "fg" for c in COORDS["s"]]
    text = unparse_ir(aliases["g__s_y"])
    assert text == "2 * (w[1, 0] * S__s_x + w[1, 1] * S__s_y + w[1, 2] * S__s_z)"
    assert copy.deepcopy(aliases) == dict(aliases)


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
