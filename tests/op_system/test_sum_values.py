"""A plain sum variable is the value of a continuous coordinate (#424)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pytest

from op_system import compile_spec, dependency_structure, normalize_rhs
from op_system._errors import InvalidRhsSpecError
from op_system._sum_values import CoordinateValues

Z = np.array([0.0, 1.0, 3.0])
WEIGHTS = np.array([0.5, 1.5, 1.0])
W = np.array([2.0, 3.0, 5.0])
AXES: list[dict[str, Any]] = [
    {"name": "z", "type": "continuous", "coords": [0.0, 1.0, 3.0]},
    {"name": "s", "coords": ["x", "y"]},
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("integrate_over(W[z:v]*v, z=v)", (WEIGHTS * W * Z).sum()),
        ("integrate_over(W[z]*z, z=z)", (WEIGHTS * W * Z).sum()),
        ("integrate_over(v, z=v)", 4.5),
        ("integrate_over(v, z='v')", 4.5),
        ("  integrate_over(W[z:v]*v, z=v)", (WEIGHTS * W * Z).sum()),
        ("\\n    integrate_over(W[z:v]*v, z=v)\\n", (WEIGHTS * W * Z).sum()),
        ("integrate_over(W[z:\ufb01]*\ufb01, z=\ufb01)", (WEIGHTS * W * Z).sum()),
        ("apply_along(W[z:v]*v**2, z=v)", (WEIGHTS * W * Z**2).sum()),
        (
            "apply_along(\\n W[z:v]\\n *v, z=v, kernel=integrate)",
            (WEIGHTS * W * Z).sum(),
        ),
        ("integrate_over(W[z:v]/(1+v)*q, z=v)", 2 * (WEIGHTS * W / (1 + Z)).sum()),
        (
            "integrate_over(v*integrate_over(W[z:v]*v, z=v), z=v)",
            4.5 * (WEIGHTS * W * Z).sum(),
        ),
        (
            "integrate_over(integrate_over(W[z:v]*(v - u), z=v), z=u)",
            3.0 * (WEIGHTS * W * Z).sum() - 4.5 * (WEIGHTS * W).sum(),
        ),
        ("sum_over(integrate_over(k[s:i]*v, z=v), s=i)", 4.5 * 3.0),
        ("integrate_over(W[z:q]*q, z=q) + q", (WEIGHTS * W * Z).sum() + 2.0),
    ],
)
@pytest.mark.parametrize("kind", ["equation", "alias", "rate", "aliased rate"])
def test_value_of_the_coordinate(text: str, expected: float, kind: str) -> None:
    """Derivatives, propensities and the text use the value of the coordinate."""
    text = text.replace("\\n", "\n")
    spec: dict[str, Any] = {"axes": AXES, "state": ["W[z]", "T", "B"]}
    used = text
    if "alias" in kind:
        spec["aliases"] = {"f": text}
        used = "f"
    if "rate" in kind:
        spec["kind"] = "transitions"
        spec["transitions"] = [{"from": "T", "to": "B", "rate": used, "name": "r"}]
    else:
        spec["kind"] = "expr"
        spec["equations"] = {"W[z]": "0", "T": f"-({used})", "B": used}
    before = deepcopy(spec)
    params = {"q": 2.0, "k": np.array([1.0, 2.0])}
    compiled = compile_spec(spec)
    assert spec == before
    derivative = compiled.eval_fn(0.0, np.array([*W, 1.0, 0.0]), **params)
    np.testing.assert_allclose(derivative, [0.0, 0.0, 0.0, -expected, expected])
    for reaction in compiled.reactions:
        state = {"W": W, "T": np.array(1.0), "B": np.array(0.0)}
        propensity = np.asarray(reaction.propensity_fn(0.0, state, **params))
        np.testing.assert_allclose(propensity, expected)
    assert set(compiled.param_names) <= {"q"}
    assert dependency_structure(compiled).status == "reported"


def test_value_in_a_filtered_sum() -> None:
    """A filtered sum reads the same values as one over a parameter."""
    compiled = [
        compile_spec({
            "kind": "expr",
            "axes": AXES,
            "state": ["W[z]", "T"],
            "equations": {
                "W[z]": "0",
                "T": f"apply_along(W[z:v]*{factor}, z=v in [1.0, 3.0])",
            },
        })
        for factor in ("v", "c[z:v]")
    ]
    y = np.array([*W, 0.0])
    result = compiled[0].eval_fn(0.0, y)
    np.testing.assert_allclose(result, compiled[1].eval_fn(0.0, y, c=Z))
    assert np.asarray(result)[3] > 0


def test_text_has_the_value() -> None:
    """The written-out sum has the numbers of the axis."""
    rhs = normalize_rhs({
        "kind": "expr",
        "axes": AXES,
        "state": ["W[z]", "T"],
        "equations": {"W[z]": "0", "T": "integrate_over(W[z:v]*v, z=v)"},
    })
    assert rhs.equations[3] == (
        "0.5 * W__z_0_0 * 0.0 + 1.5 * W__z_1_0 * 1.0 + 1.0 * W__z_3_0 * 3.0"
    )
    assert rhs.param_names == ()


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_value_in_other_namespaces(backend: str) -> None:
    """The values reach the arrays of the caller."""
    xp: Any = pytest.importorskip("jax.numpy" if backend == "jax" else "torch")
    compiled = compile_spec({
        "kind": "expr",
        "axes": AXES,
        "state": ["W[z]", "T"],
        "equations": {"W[z]": "0", "T": "integrate_over(W[z:v]*v, z=v)"},
    })
    result = compiled.eval_fn(0.0, xp.asarray([*W, 0.0], dtype=xp.float32))
    np.testing.assert_allclose(np.asarray(result), [0.0, 0.0, 0.0, 19.5])


@pytest.mark.parametrize("axis_type", ["categorical", "ordinal"])
@pytest.mark.parametrize("place", ["equation", "alias", "rate"])
def test_label_has_no_value(axis_type: str, place: str) -> None:
    """A plain variable over labels is refused, with the place and a remedy."""
    text = "sum_over(T[s:u]*u, s=u)"
    spec: dict[str, Any] = {
        "axes": [{"name": "s", "type": axis_type, "coords": ["x", "y"]}],
        "state": ["T[s]"],
        "kind": "transitions" if place == "rate" else "expr",
    }
    if place == "rate":
        spec["transitions"] = [{"from": "T[s=x]", "to": "T[s=y]", "rate": text}]
    else:
        spec["equations"] = {"T[s]": text if place == "equation" else "f"}
        spec["aliases"] = {"f": text} if place == "alias" else {}
    where = {
        "equation": r"equations\['T\[s\]'\]",
        "alias": r"aliases\['f'\]",
        "rate": r"transitions\[0\]\.rate",
    }[place]
    with pytest.raises(InvalidRhsSpecError, match=rf"{where}: 'u' is the variable"):
        normalize_rhs(spec)


def test_rate_may_have_a_parameter_named_like_a_summed_axis() -> None:
    """The sum that a flow adds is not written by the user and has no variable."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": [{"name": "s", "coords": ["x", "y"]}],
        "state": ["T[s]", "B"],
        "transitions": [{"from": "T[s]", "to": "B", "rate": "2*s"}],
    })
    result = compiled.eval_fn(0.0, np.array([1.0, 2.0, 0.0]), s=5.0)
    np.testing.assert_allclose(result, [-10.0, -20.0, 30.0])


@pytest.mark.parametrize(
    "text", ["W[z:v] + v", "integrate_over(W[z:v], z=v) + v", "integrate_over(W["]
)
def test_other_expressions_stay(text: str) -> None:
    """An expression without such a variable is not rewritten."""
    values = CoordinateValues(AXES)
    assert values.rewrite(text, where="rate") is text
    assert values.axes == {}


@pytest.mark.parametrize("place", ["equation", "rate"])
def test_label_after_a_blank_has_no_value(place: str) -> None:
    """A blank before the expression does not hide the variable."""
    text = " sum_over(k[s:v]*v, s=v)"
    spec: dict[str, Any] = {"axes": AXES, "state": ["T", "B"]}
    if place == "equation":
        spec |= {"kind": "expr", "equations": {"T": text, "B": "0"}}
    else:
        spec |= {
            "kind": "transitions",
            "transitions": [{"from": "T", "to": "B", "rate": text, "name": "r"}],
        }
    with pytest.raises(InvalidRhsSpecError, match="labels"):
        normalize_rhs(spec)


@pytest.mark.parametrize("extra", ["", "*b[time]"])
def test_value_on_the_time_axis(extra: str) -> None:
    """The coordinates of the time axis are not a parameter that changes in time."""
    spec = {
        "kind": "expr",
        "axes": [{"name": "time", "type": "continuous", "coords": [0.0, 1.0, 3.0]}],
        "state": ["W[time]", "T"],
        "equations": {
            "W[time]": "0",
            "T": f"integrate_over(W[time:v]*v, time=v){extra}",
        },
    }
    compiled = compile_spec(spec)
    assert [name for name, _ in normalize_rhs(spec).time_varying_params] == (
        ["b"] if extra else []
    )
    params = {"b": np.array([2.0, 2.0, 2.0])} if extra else {}
    result = compiled.eval_fn(0.5, np.array([*W, 0.0]), **params)
    np.testing.assert_allclose(result[3], (WEIGHTS * W * Z).sum() * (2 if extra else 1))


def test_text_of_a_negative_value_in_a_power() -> None:
    """``(-2.0) ** 2`` needs its parentheses."""
    rhs = normalize_rhs({
        "kind": "expr",
        "axes": [{"name": "z", "type": "continuous", "coords": [-2.0, -1.0, 3.0]}],
        "state": ["T"],
        "equations": {"T": "integrate_over(v**2, z=v)"},
    })
    # Trapezoidal weights 0.5, 2.5 and 2.
    assert eval(rhs.equations[0]) == pytest.approx(2.0 + 2.5 + 18.0)  # ruff: ignore[suspicious-eval-usage]


def test_undeclared_axis_is_named() -> None:
    """A sum over an unknown axis is not reported as a sum over labels."""
    with pytest.raises(InvalidRhsSpecError, match="nope"):
        normalize_rhs({
            "kind": "expr",
            "axes": AXES,
            "state": ["W[z]", "T"],
            "equations": {"W[z]": "0", "T": "integrate_over(W[z:v]*v, nope=v)"},
        })


def test_history_option_reads_the_current_cell_in_a_sum() -> None:
    """Each cell keeps its own option while the signal is summed."""

    class Provider:
        @staticmethod
        def query(signal_id: int, body: Any, **options: Any) -> Any:  # ruff: ignore[any-type]
            del signal_id
            return body * options["window"]

    term = "sum_over(convolve_history(U[a:b], kernel=g, window=V[a]), a=b)"
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q"]}],
        "state": ["U[a]"],
        "equations": {"U[a]": term},
    })
    history_eval = compiled.history_eval_fn
    assert history_eval is not None
    result = history_eval(
        0.0,
        {"U": np.array([2.0, 3.0])},
        history_provider=Provider(),
        V=np.array([11.0, 13.0]),
    )

    np.testing.assert_allclose(result["U"], [55.0, 65.0])
