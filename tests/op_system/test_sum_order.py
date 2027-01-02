"""Sums of products are evaluated over one axis at a time with the same result."""

from __future__ import annotations

from importlib import import_module
from typing import Any

import numpy as np
import pytest

from op_system import _ir_lower, array_namespace, compile_spec

NUMBERS = {
    "a": [0.0, 0.5, 1.5, 2.0],
    "b": [0.0, 1.0, 1.5, 3.0, 3.5],
    "x": [0.0, 0.5, 1.5, 2.0, 4.0, 5.0],
}
LABELS = {axis: [f"{axis}{i}" for i in range(len(c))] for axis, c in NUMBERS.items()}
LABEL_AXES: list[dict[str, Any]] = [
    {"name": "a", "coords": LABELS["a"]},
    {"name": "b", "type": "ordinal", "coords": LABELS["b"]},
    {"name": "x", "coords": LABELS["x"]},
]
NUMBER_AXES: list[dict[str, Any]] = [
    {"name": axis, "type": "continuous", "coords": c} for axis, c in NUMBERS.items()
]
SHAPES = {"a": 4, "b": 5, "x": 6}
PARAMETERS = {
    "M": ("a", "a"),
    "C": ("b", "b"),
    "K": ("x", "x"),
    "G": ("a", "b"),
    "p": ("a",),
    "q": ("b",),
    "r": ("x",),
}
BODIES = [
    "M[a, a:i] * C[b, b:j] * K[x, x:k] * U[a:i, b:j, x:k]",
    "-k0 * M[a, a:i] * C[b, b:j] * U[a:i, b:j, x:k] / p[a:i]",
    "M[a, a:i] / (q[b:j] / U[a:i, b:j, x:k]) * r[x:k] / k0",
    "1 / (p[a:i] * q[b:j] * r[x:k])",
    "M[a, a:i] * p[a] * (U[a:i, b:j, x:k] + U[a, b:j, x:k]) * q[b:j]",
    "G[a:i, b:j] * G[a, b:j] * G[a:i, b] * U[a:i, b:j, x:k]",
    "M[a, a:i] * q[b:j] * r[x:k] * apply_along(U[a:i, b:n, x:k] * C[b, b:n], b=n)",
    "M[a:i, a] * C[b:j, b] * K[x:k, x] * U[a:i, b:j, x:k] * p[a]",
    "M[a, a:i] * U[a:i, b:j, x:k] ** 2 * (k0 + q[b:j])",
    "p[a:i] * q[b:j] * r[x:k] * U[a:i, b:j, x:k]",
]
CALLS = [
    ("sum_over({}, a=i, b=j, x=k)", LABEL_AXES),
    ("sum_over({}, a=i in [a0, a2, a3], b=j in [b1, b3], x=k in [x4, x1])", LABEL_AXES),
    ("sum_over({}, x=k, a=i in [a1], b=j)", LABEL_AXES),
    ("sum_over(sum_over({}, a=i, b=j), x=k)", LABEL_AXES),
    ("integrate_over({}, a=i, b=j, x=k)", NUMBER_AXES),
    ("integrate_over({}, x=k in [0.5, 4.0], a=i, b=j in [1.0, 3.5])", NUMBER_AXES),
    ("integrate_over(sum_over({}, a=i, b=j), x=k)", [*LABEL_AXES[:2], NUMBER_AXES[2]]),
]


def _spec(rate: str, axes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "kind": "expr",
        "axes": axes,
        "state": ["U[a, b, x]"],
        "equations": {"U[a, b, x]": rate},
    }


def _inputs() -> dict[str, Any]:
    rng = np.random.default_rng(3)
    arrays: dict[str, Any] = {
        name: 0.5 + rng.random([SHAPES[axis] for axis in axes])
        for name, axes in PARAMETERS.items()
    }
    return {**arrays, "k0": 0.7, "U": 0.5 + rng.random((4, 5, 6))}


def _evaluate(rate: str, axes: list[dict[str, Any]]) -> Any:  # ruff: ignore[any-type]
    inputs = _inputs()
    compiled = compile_spec(_spec(rate, axes))
    assert compiled.pytree_eval_fn is not None
    return compiled.pytree_eval_fn(0.0, {"U": inputs.pop("U")}, **inputs)["U"]


@pytest.mark.parametrize(("call", "axes"), CALLS)
@pytest.mark.parametrize("body", BODIES)
def test_result_is_the_written_sum(
    body: str,
    call: str,
    axes: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Products, divisions, filters and weights keep their meaning."""
    rate = call.format(body)
    actual = _evaluate(rate, axes)
    monkeypatch.setattr(_ir_lower, "_try_ordered_sums", lambda *_a, **_k: None)

    np.testing.assert_allclose(actual, _evaluate(rate, axes), rtol=1e-12)


@pytest.mark.parametrize(
    "rate",
    [
        "p[a] * sum_over(q[b:j] * k0 * k0 * k0, b=j)",
        "sum_over(q[b:j] * k0 * k0 * k0, b=j)",
        "sum_over(k0 * k0 * p[a:i] * q[b:j], a=i, b=j)",
        "sum_over(k0 * k0 * p[a:i] * q[b:j], a=i, b=j) * U[a, b, x]",
        "p[a] * sum_over(M[a, a:i] * U[a:i, b, x] * k0 * q[b] * r[x], a=i)",
        "sum_over(G[a, b:j] * U[a, b:j, x], b=j) / sum_over(p[a:i] * k0 * k0, a=i)",
        "sum_over(G[a:i, b:j] * q[b:j] * r[x] * r[x] * k0, a=i, b=j)",
        "sum_over(k0 * k0 * k0 * p[a:a1] * q[b:j], b=j)",
        "sum_over(p[a:i] * sum_over(q[b:j] * k0 * k0 * k0, b=j) * k0 * k0, a=i)",
    ],
)
def test_sums_with_fewer_axes_than_the_state(
    rate: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sum can give a number or an array without some axes of the cells."""
    actual = _evaluate(rate, LABEL_AXES)
    monkeypatch.setattr(_ir_lower, "_try_ordered_sums", lambda *_a, **_k: None)

    np.testing.assert_allclose(actual, _evaluate(rate, LABEL_AXES), rtol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize(
    "rate",
    [
        "sum_over(M[a, a:i] * U[a:i, b, x] * q[b:j] * q[b:j], a=i, b=j)",
        "sum_over(M[a, a:i] * U[a:i, b, x] * q[b:j] * r[x:k], a=i, b=j, x=k)",
        "sum_over(M[a, a:i] * U[a:i, b:j, x] / (q[b:j] * q[b:j]), a=i, b=j)",
        "sum_over(M[a, a:i] * q[b:j] * q[b:j] * U[a:i, b:j, x], a=i, b=j)",
        "sum_over(M[a, a:i] * U[a:i, b, x] * total[b:j] * total[b:j], a=i, b=j)",
        "sum_over(M[a, a:i] * U[a:i, b:j, x] * total[b:j] * total[b:j], a=i, b=j)",
    ],
)
def test_integer_parameters_do_not_overflow(rate: str, backend: str) -> None:
    """Counts of a population can be 32-bit integers."""
    module = pytest.importorskip(backend)
    xp = import_module("jax.numpy") if backend == "jax" else module
    inputs = _inputs()
    inputs["q"], inputs["r"] = np.full(5, 10**9), np.full(6, 10**9)
    spec = {**_spec(rate, LABEL_AXES), "aliases": {"total[b]": "q[b]"}}
    compiled = compile_spec(spec)
    assert compiled.pytree_eval_fn is not None
    results = []
    for kind in ("f8", "i4"):
        arrays = {name: xp.asarray(np.asarray(v)) for name, v in inputs.items()}
        for name in ("q", "r"):
            arrays[name] = xp.asarray(inputs[name].astype(kind))
        state = {"U": arrays.pop("U")}
        results.append(np.asarray(compiled.pytree_eval_fn(0.0, state, **arrays)["U"]))

    np.testing.assert_allclose(results[1], results[0], rtol=1e-5)


def test_numba_evaluates_ordered_sums() -> None:
    """Sums over several axes, and products without a state, are native."""
    pytest.importorskip("numba")
    compile_numba = import_module("op_system.numba").compile_numba
    inputs = _inputs()
    state = inputs.pop("U").ravel()
    for rate in (
        CALLS[0][0].format(BODIES[0]),
        CALLS[0][0].format(BODIES[3]),
        "p[a] * sum_over(q[b:j] * k0 * k0 * k0, b=j)",
        "sum_over(q[b:j] * k0 * k0 * k0, b=j)",
    ):
        compiled = compile_spec(_spec(rate, LABEL_AXES))
        native = compile_numba(compiled)
        parameters = native.pack_parameters({
            item.name: inputs[item.name] for item in native.parameter_layout
        })
        np.testing.assert_allclose(
            native.evaluate(0.0, state, parameters),
            compiled.eval_fn(0.0, state, **inputs),
            rtol=1e-12,
        )


@pytest.mark.parametrize(
    "body",
    [
        "0 + M[a, a:i] * C[b, b:j] * U[a:i, b:j, x]",
        "M[a, a:i] * C[b, b:j] * U[a:i, b:j, x] * convolve_history(p[a:i], kernel=g)",
        "M[a, a:i] + C[b, b:j] * U[a:i, b:j, x]",
        "M[a, a:i] * C[b, b:j] * U[a:i, b:j, x] * total",
    ],
)
def test_written_form_is_kept(body: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A sum is the way to keep the order; history needs one body for a signal."""
    results = []
    original = _ir_lower._try_ordered_sums  # ruff: ignore[private-member-access]

    def record(*args: Any, **options: Any) -> Any:  # ruff: ignore[any-type]
        results.append(original(*args, **options))
        return results[-1]

    monkeypatch.setattr(_ir_lower, "_try_ordered_sums", record)
    spec = _spec(f"sum_over({body}, a=i, b=j)", LABEL_AXES)
    compile_spec({**spec, "aliases": {"total[b]": "q[b]"}})

    assert results
    assert all(result is None for result in results)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_other_array_libraries(backend: str) -> None:
    """The ordered sums use functions that each library has."""
    module = pytest.importorskip(backend)
    xp = import_module("jax.numpy") if backend == "jax" else module
    call, axes = CALLS[5]
    inputs = {name: xp.asarray(value) for name, value in _inputs().items()}
    rate = call.format(BODIES[1])
    compiled = compile_spec(_spec(rate, axes))
    assert compiled.pytree_eval_fn is not None
    actual = compiled.pytree_eval_fn(0.0, {"U": inputs.pop("U")}, **inputs)["U"]

    np.testing.assert_allclose(np.asarray(actual), _evaluate(rate, axes), rtol=1e-5)


def test_large_product_array_is_not_built(monkeypatch: pytest.MonkeyPatch) -> None:
    """No intermediate array has all axes of the written product."""
    sizes: list[int] = []
    original = array_namespace(np.ones(1)).sum

    def record(array: Any, **options: Any) -> Any:  # ruff: ignore[any-type]
        sizes.append(array.size)
        return original(array, **options)

    call, axes = CALLS[0]
    compiled = compile_spec(_spec(call.format(BODIES[0]), axes))
    inputs = _inputs()
    state = {"U": inputs.pop("U")}
    assert compiled.pytree_eval_fn is not None
    monkeypatch.setattr(array_namespace(state["U"]), "sum", record)
    compiled.pytree_eval_fn(0.0, state, **inputs)

    # Summed over ``a``, ``b`` and ``x``: the smallest array first.
    assert sizes == [480, 600, 720]
