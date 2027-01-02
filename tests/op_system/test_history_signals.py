"""Ids of history signals over a whole model (#431)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_system import CompiledRhs, compile_spec

U = np.array([3.0, 5.0])
W = np.array([1.0, 2.0])
M = np.arange(1.0, 7.0).reshape(2, 3)


def _signal(body: str, window: int = 3) -> str:
    return f"convolve_history({body}, kernel=gamma, window={window})"


def _compile(equations: dict[str, str], **blocks: object) -> CompiledRhs:
    return compile_spec({
        "kind": "expr",
        "axes": [
            {"name": "a", "coords": ["p", "q"]},
            {"name": "s", "coords": ["x", "y", "z"]},
            {"name": "r", "coords": ["f", "g", "h", "i"]},
        ],
        "state": list(equations),
        "equations": equations,
        **blocks,
    })


class _Provider:
    """Keep the body of each signal, and return it times the window."""

    def __init__(self) -> None:
        self.bodies: dict[int, list[np.ndarray[Any, Any]]] = {}

    def query(self, signal_id: int, body: object, **options: object) -> object:
        """Record the body.

        Returns:
            The body times the window.
        """
        self.bodies.setdefault(signal_id, []).append(np.asarray(body))
        return np.asarray(body) * options["window"]


def _query(
    compiled: CompiledRhs,
    parameters: dict[str, Any] | None = None,
    **state: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[dict[str, Any], _Provider]:
    """Evaluate the model, and check that each id stands for one signal.

    Returns:
        The derivatives and the provider.
    """
    provider = _Provider()
    assert compiled.history_eval_fn is not None
    result = compiled.history_eval_fn(
        0.0, state, history_provider=provider, **parameters or {}
    )
    ids = [item["signal_id"] for item in compiled.history_requirements]
    assert ids == list(range(len(ids)))
    assert sorted(provider.bodies) == ids
    for bodies in provider.bodies.values():
        for body in bodies:
            np.testing.assert_array_equal(body, bodies[0])
            assert body.shape == bodies[0].shape
    assert compiled.body_eval_fn is not None
    values = compiled.body_eval_fn(0.0, state, **parameters or {})
    assert sorted(values) == ids
    for signal_id, value in values.items():
        np.testing.assert_array_equal(value, provider.bodies[signal_id][0])
    return dict(result), provider


def test_equations_have_their_own_signals() -> None:
    """Both signals had the id 0."""
    compiled = _compile({"U[a]": _signal("U[a]"), "W[a]": _signal("W[a]")})
    result, provider = _query(compiled, U=U, W=W)
    np.testing.assert_array_equal(result["U"], 3 * U)
    np.testing.assert_array_equal(result["W"], 3 * W)
    np.testing.assert_array_equal(provider.bodies[0][0], U)
    np.testing.assert_array_equal(provider.bodies[1][0], W)
    assert [
        (item["scope"], item["signal_expr"]) for item in compiled.history_requirements
    ] == [("equation:0", "U[a]"), ("equation:2", "W[a]")]


def test_equal_signals_share_an_id() -> None:
    """A signal is queried once for states of one shape, also next to others."""
    shared = f"W[a] * {_signal('U[a] * W[a]')}"
    compiled = _compile({
        "U[a]": f"-{shared} + U[a] * W[a]",
        "W[a]": f"{shared} + {_signal('W[a]')}",
    })
    result, provider = _query(compiled, U=U, W=W)
    np.testing.assert_array_equal(result["U"], -3 * W * U * W + U * W)
    np.testing.assert_array_equal(result["W"], 3 * W * U * W + 3 * W)
    assert [len(bodies) for bodies in provider.bodies.values()] == [1, 1]
    assert [item["signal_expr"] for item in compiled.history_requirements] == [
        "U[a] * W[a]",
        "W[a]",
    ]


def test_options_are_part_of_a_signal() -> None:
    """Two windows need two buffers."""
    compiled = _compile({"U[a]": f"{_signal('U[a]', 3)} + {_signal('U[a]', 5)}"})
    result, _ = _query(compiled, U=U)
    np.testing.assert_array_equal(result["U"], 8 * U)
    assert len(compiled.history_requirements) == 2


def test_filters_and_kernels_are_part_of_a_signal() -> None:
    """Sums over different coordinates or with different weights are not mixed."""
    compiled = _compile({
        "U[a]": "0",
        "X": _signal("sum_over(U[a:v], a=v in [p])"),
        "Y": _signal("sum_over(U[a:v], a=v in [q])"),
    })
    result, _ = _query(compiled, U=U, X=np.array(0.0), Y=np.array(0.0))
    np.testing.assert_array_equal([result["X"], result["Y"]], 3 * U)
    assert [item["signal_expr"] for item in compiled.history_requirements] == [
        "sum_over(U[a:v], a=v in [p])",
        "sum_over(U[a:v], a=v in [q])",
    ]


def test_an_id_has_one_array_layout() -> None:
    """A sum over another axis queries the same signal with one more dimension."""
    compiled = _compile({
        "U[a]": f"{_signal('U[a]')} + sum_over({_signal('U[a]')} * M[a, s], s=s)",
        "M[a, s]": "0",
    })
    result, provider = _query(compiled, U=U, M=M)
    np.testing.assert_array_equal(result["U"], 3 * U + 3 * U * M.sum(axis=1))
    shapes = [bodies[0].shape for bodies in provider.bodies.values()]
    assert shapes == [(2,), (2, 1)]


@pytest.mark.parametrize(
    ("body", "variable", "text"),
    [
        ("U[a:v]", "v", "U[a]"),
        ("U[a]", "a", "U[a]"),
        ("U[a] * U[a:v]", "v", "U[a] * U[a:v]"),
    ],
)
def test_signal_in_a_sum_is_written_with_its_variable(
    body: str, variable: str, text: str
) -> None:
    """The record does not show the names that the compiler gives to axes."""
    compiled = _compile({"U[a]": f"sum_over({_signal(body)}, a={variable})"})
    result, _ = _query(compiled, U=U)
    other = U if "*" in body else 1.0
    np.testing.assert_array_equal(result["U"], 3 * U.sum() * other * np.ones(2))
    assert [item["signal_expr"] for item in compiled.history_requirements] == [text]


def test_abandoned_product_leaves_no_signal() -> None:
    """The sum is first tried as a product of a matrix and a vector."""
    compiled = _compile({
        "T[s]": f"sum_over(M[a:v, s] * ({_signal('U[a:v]')} + T[s]), a=v)",
        "U[a]": "0",
        "M[a, s]": "0",
    })
    result, _ = _query(compiled, T=np.ones(3), U=U, M=M)
    np.testing.assert_array_equal(result["T"], M.T @ (3 * U + 1))


def test_signals_of_aliases_and_scalars() -> None:
    """Aliases come first, and names are those of the specification."""
    compiled = _compile(
        {"T": f"h + {_signal('2 * T')}", "U[a]": _signal("U[a] + T")},
        aliases={"h": _signal("sum_over(U[a], a=a)")},
    )
    result, _ = _query(compiled, T=np.array(7.0), U=U)
    np.testing.assert_array_equal(result["T"], 3 * 8.0 + 3 * 14.0)
    np.testing.assert_array_equal(result["U"], 3 * (U + 7.0))
    assert [
        (item["scope"], item["signal_expr"]) for item in compiled.history_requirements
    ] == [
        ("alias:h", "sum_over(U[a], a=a)"),
        ("equation:0", "2 * T"),
        ("equation:1", "U[a] + T"),
    ]


def test_block_function_uses_the_same_ids() -> None:
    """A provider can serve the function of one block, too."""
    compiled = _compile(
        {"U[a]": _signal("U[a]"), "M[a, s]": _signal("M[a, s] * U[a]")},
        factorize_axes=["a"],
    )
    assert compiled.block_body_eval_fn is not None
    bodies = compiled.block_body_eval_fn(
        0.0, {"U": np.array(3.0), "M": np.array([1.0, 2.0, 3.0])}
    )
    assert compiled.body_eval_fn is not None
    whole = compiled.body_eval_fn(0.0, {"U": U, "M": M})
    assert sorted(bodies) == sorted(whole) == [0, 1]
    for signal_id, body in bodies.items():
        np.testing.assert_array_equal(body, np.asarray(whole[signal_id])[0])


def test_block_function_of_a_matrix_product_is_offered() -> None:
    """Without the axis ``a``, the body has one dimension of length one less."""
    compiled = _compile(
        {"M[a, s]": f"-M[a, s] * sum_over(Q[s, r:v] * {_signal('e[r:v]')}, r=v)"},
        factorize_axes=["a"],
    )
    assert compiled.block_history_eval_fn is not None
    weights = np.arange(12.0).reshape(3, 4)
    rates = np.array([1.0, 2.0, 3.0, 4.0])
    result = compiled.block_history_eval_fn(
        0.0, {"M": M[1]}, history_provider=_Provider(), Q=weights, e=rates
    )
    np.testing.assert_allclose(result["M"], -M[1] * 3 * (weights @ rates))


def test_block_function_with_other_ids_is_not_offered() -> None:
    """Without the axis ``a``, the two layouts of ``k[s]`` are one signal."""
    signal = _signal("k[s]")
    compiled = _compile(
        {
            "M[a, s]": f"{signal} + {_signal('M[a, s]')}",
            "U[a]": f"sum_over({signal} * M[a, s], s=s)",
            "N[s, a]": f"{signal} * N[s, a]",
        },
        factorize_axes=["a"],
    )
    assert len(compiled.history_requirements) == 3
    assert compiled.block_pytree_eval_fn is not None
    assert compiled.block_body_eval_fn is None
    assert compiled.block_history_eval_fn is None


def test_block_function_with_exchanged_ids_is_not_offered() -> None:
    """The number of signals is the same, but the ids 0 and 1 change places."""
    compiled = compile_spec({
        "kind": "expr",
        "axes": [
            {"name": "a", "coords": ["p", "q"]},
            {"name": "s", "coords": ["x", "y", "z"]},
            {"name": "r", "coords": ["f", "g", "h", "i"]},
        ],
        "state": ["M[a, s]", "N[a, r]"],
        "equations": {
            "M[a, s]": (
                f"sum_over(Q[s, r:v] * {_signal('e[r:v]')}, r=v)"
                f" + M[a, s] * sum_over({_signal('e[r:v]')}, r=v)"
                f" + M[a, s] * sum_over({_signal('d[r:v]')}, r=v)"
            ),
            "N[a, r]": f"{_signal('e[r]')} * N[a, r]",
        },
        "factorize_axes": ["a"],
    })
    assert compiled.block_pytree_eval_fn is not None
    assert compiled.block_body_eval_fn is None


def test_shared_signal_in_a_sum_is_queried() -> None:
    """The sum needs the signal with one more dimension, so there are two ids."""
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q"]}],
        "state": ["U[a]", "W[a]"],
        "equations": {
            "U[a]": _signal("U[a]"),
            "W[a]": f"sum_over({_signal('U[a]')} * K[a, a:v], a=v)",
        },
    })
    contacts = np.array([[1.0, 2.0], [3.0, 5.0]])
    result, _ = _query(compiled, {"K": contacts}, U=U, W=U)
    np.testing.assert_allclose(result["W"], 3 * U * contacts.sum(axis=1))


def test_both_orders_of_one_axis_have_their_own_ids() -> None:
    """The second sum is taken in the other order, which transposes the array."""
    signal = _signal("K[a:v, a:w]")
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q"]}],
        "state": ["U[a]", "W[a]"],
        "equations": {
            "U[a]": f"sum_over(sum_over({signal} * k[a], a=w), a=v)",
            "W[a]": f"sum_over(sum_over({signal} * k[a], a=v), a=w)",
        },
    })
    contacts = np.array([[1.0, 2.0], [3.0, 5.0]])
    rate = np.array([1.0, 10.0])
    result, _ = _query(compiled, {"K": contacts, "k": rate}, U=U, W=U)
    for name in ("U", "W"):
        np.testing.assert_allclose(result[name], 3 * contacts.sum() * rate)


def test_scalar_alias_is_written_with_its_name() -> None:
    """Also if the equations share an expression."""
    compiled = compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q"]}],
        "state": ["U[a]", "W[a]"],
        "aliases": {"h": "sum_over(U[a], a=a)"},
        "equations": {
            "U[a]": f"-(k[a] * U[a] + W[a]) + {_signal('h * U[a]')}",
            "W[a]": "k[a] * U[a] + W[a]",
        },
    })
    assert [item["signal_expr"] for item in compiled.history_requirements] == [
        "h * U[a]"
    ]


DEPTHS = np.array([0.5, 1.5, 2.5])


def _over_depth(rate: str, aliases: dict[str, str] | None = None) -> CompiledRhs:
    continuous = {
        "name": "z",
        "type": "continuous",
        "domain": {"lb": 0.5, "ub": 2.5},
        "size": 3,
    }
    return compile_spec({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["p", "q"]}, continuous],
        "state": ["U[a]"],
        "equations": {"U[a]": rate},
        "aliases": aliases or {},
    })


@pytest.mark.parametrize("in_alias", [False, True])
@pytest.mark.parametrize(
    ("window", "values"),
    [
        ("v", DEPTHS),
        ("1*v", DEPTHS),
        ("lag*v + W[z:v]", 2 * DEPTHS + [1.0, 2.0, 4.0]),
        ("integrate_over(w, z=w)", 3.0),
        ("integrate_over(v, z=v) * v", 3.0 * DEPTHS),
    ],
)
def test_options_read_the_value_of_a_sum_variable(
    window: str, values: np.ndarray[Any, Any] | float, *, in_alias: bool
) -> None:
    """The variable is the coordinate, as in the signal (#447)."""
    weight = np.array([1.0, 2.0, 4.0])
    signal = f"convolve_history(W[z:v] * U[a], kernel=gamma, window={window})"
    rate = f"integrate_over({signal}, z=v)"
    compiled = _over_depth("A[a]", {"A[a]": rate}) if in_alias else _over_depth(rate)
    result, _ = _query(
        compiled, {"W": weight, **({"lag": 2.0} if "lag" in window else {})}, U=U
    )
    trapezoid = np.array([0.5, 1.0, 0.5])
    np.testing.assert_allclose(result["U"], U * (trapezoid * weight * values).sum())


def test_an_option_can_vary_where_the_signal_does_not() -> None:
    """The window alone depends on the summed coordinate."""
    compiled = _over_depth(f"integrate_over({_signal('U[a]')}, z=v)".replace("3", "v"))
    result, _ = _query(compiled, U=U)
    np.testing.assert_allclose(result["U"], 3.0 * U)


def test_kernel_names_and_parameters_stay_names() -> None:
    """A kernel can share its name with the variable of a sum."""
    compiled = _over_depth(
        "integrate_over(convolve_history(W[z:v] * U[a], kernel=v, window=lag), z=v)"
    )
    assert compiled.history_requirements[0]["options"] == {
        "kernel": "v",
        "window": "lag",
    }


def test_labels_are_refused_in_options() -> None:
    """The coordinates of a categorical axis have no value."""
    with pytest.raises(ValueError, match="'b' is the variable of a sum over 'a'"):
        _over_depth("sum_over(convolve_history(U[a:b], kernel=gamma, window=b), a=b)")


NESTED_AXES = [
    {"name": "a", "coords": ["p", "q"]},
    {"name": "z", "type": "continuous", "coords": [0.0, 1.0]},
    {"name": "y", "type": "continuous", "coords": [0.0, 10.0]},
]


@pytest.mark.parametrize("in_alias", [False, True])
@pytest.mark.parametrize(
    ("sums", "body", "window"),
    [
        # Nested sums with one variable name, and names of axes as variables.
        ("integrate_over(integrate_over({}, y=v), z=v)", "U[a]", "v"),
        ("integrate_over(integrate_over({}, y=y), z=z)", "U[a]", "y"),
        ("integrate_over(integrate_over({}, y=y), z=z)", "W[z:z] * U[a]", "y + z"),
        ("integrate_over({}, z=y)", "U[a]", "y"),
        # Two sums over one axis, of which the signal reads one.
        ("integrate_over(integrate_over({}, z=w), z=v)", "W[z:w] * U[a]", "w - v"),
        (
            "integrate_over(integrate_over({}, z=w), z=v)",
            "W[z:w] * U[a]",
            "W[z:w] + 2 * W[z:v]",
        ),
        # The option reads the outer variable only.
        ("integrate_over(integrate_over({}, y=w), z=v)", "W[z:v] * U[a]", "v"),
    ],
)
def test_options_in_nested_sums(
    sums: str, body: str, window: str, *, in_alias: bool
) -> None:
    """A provider that multiplies gives the same as the written-out product."""
    results = []
    for term in (
        f"convolve_history({body}, kernel=gamma, window={window})",
        f"({body}) * ({window})",
    ):
        rate = sums.format(term)
        compiled = compile_spec({
            "kind": "expr",
            "axes": NESTED_AXES,
            "state": ["U[a]"],
            "aliases": {"A[a]": rate} if in_alias else {},
            "equations": {"U[a]": "A[a]" if in_alias else rate},
        })
        parameters = {"W": np.array([1.0, 3.0])} if "W[" in rate else {}
        if compiled.history_requirements:
            results.append(_query(compiled, parameters, U=U)[0]["U"])
        else:
            assert compiled.pytree_eval_fn is not None
            results.append(compiled.pytree_eval_fn(0.0, {"U": U}, **parameters)["U"])
    np.testing.assert_allclose(results[0], results[1])
    assert np.abs(results[1]).min() > 0


class _Options(_Provider):
    """Keep the options too."""

    options: dict[str, Any]

    def query(self, signal_id: int, body: object, **options: object) -> object:
        """Record the options.

        Returns:
            The body.
        """
        self.options = options
        return super().query(signal_id, body, window=1)


def test_each_option_is_a_name_or_a_value() -> None:
    """Names of sum variables stay names where an option names something."""
    compiled = _over_depth(
        "integrate_over(convolve_history(W[z:v] * v * U[a], kernel=v, window=v, "
        "kernel_params=2*v, interpolation=v, history_axis=v), z=v)"
    )
    provider = _Options()
    assert compiled.history_eval_fn is not None
    compiled.history_eval_fn(0.0, {"U": U}, history_provider=provider, W=np.ones(3))
    names = ("kernel", "interpolation", "history_axis")
    assert [provider.options[name] for name in names] == ["v"] * 3
    np.testing.assert_allclose(np.ravel(provider.options["window"]), DEPTHS)
    np.testing.assert_allclose(np.ravel(provider.options["kernel_params"]), 2 * DEPTHS)


@pytest.mark.parametrize("option", ["kernel=b", "kernel=g, history_axis=b"])
def test_names_can_equal_a_variable_with_labels(option: str) -> None:
    """These options need no value of the coordinate."""
    compiled = _over_depth(
        f"sum_over(convolve_history(U[a:b], window=3, {option}), a=b)"
    )
    result, _ = _query(compiled, U=U)
    np.testing.assert_allclose(result["U"], 3 * U.sum())
