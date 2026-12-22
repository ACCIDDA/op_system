"""Stable compiled log sums preserve native values, layouts and derivatives."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any

import numpy as np
import pytest

from op_system import array_namespace, compile_spec


def _spec() -> dict[str, object]:
    return {
        "kind": "expr",
        "axes": [{"name": "g", "coords": ["a", "b", "c"]}],
        "state": ["x[g]"],
        "equations": {"x[g]": "np.logaddexp(x[g], offset)"},
    }


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_native_logaddexp_values_and_derivatives(backend: str) -> None:
    """Large common offsets retain exact equal-input derivatives and layout."""
    module = pytest.importorskip(backend)
    xp = module
    precision: Any = nullcontext()
    if backend == "jax":
        enable = getattr(module, "enable_x64", None)
        if enable is None:
            enable = module.experimental.enable_x64
        precision = enable()
        xp = pytest.importorskip("jax.numpy")
    compiled = compile_spec(_spec())
    operation = compiled.pytree_eval_fn
    assert operation is not None
    with precision:
        state = xp.asarray([1000.0, 999.0, -1000.0], dtype=xp.float64)
        offset = xp.asarray(1000.0, dtype=xp.float64)
        expected = np.asarray([
            1000.0 + math.log(2.0),
            1000.0 + math.log1p(math.exp(-1.0)),
            1000.0,
        ])
        tree: Any = operation(0.0, {"x": state}, offset=offset)
        for value in (compiled.eval_fn(0.0, state, offset=offset), tree["x"]):
            assert value.shape == state.shape
            assert value.dtype == state.dtype
            assert array_namespace(value) is array_namespace(state)
            np.testing.assert_allclose(np.asarray(value), expected, rtol=1e-14)

        def objective(y: Any, b: Any) -> Any:  # ruff: ignore[any-type]
            return xp.sum(compiled.eval_fn(0.0, y, offset=b))

        if backend == "jax":
            _, (dy, db) = module.jit(
                module.value_and_grad(objective, argnums=(0, 1)),
            )(state, offset)
            batched = module.jit(module.vmap(lambda y: objective(y, offset)))(
                xp.stack((state, state)),
            )
            np.testing.assert_allclose(batched, np.full(2, expected.sum()))
        elif backend == "torch":
            state.requires_grad_()
            offset.requires_grad_()
            dy, db = module.autograd.grad(objective(state, offset), (state, offset))
            dy, db = dy.detach().numpy(), db.detach().numpy()
        else:
            return
        expected_dy = np.asarray([0.5, 1.0 / (1.0 + math.e), 0.0])
        np.testing.assert_allclose(dy, expected_dy, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(db, 3.0 - expected_dy.sum(), rtol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_logaddexp_literal_and_negative_tail(backend: str) -> None:
    """Scalar literals and negative equal operands retain stable known values."""
    module = pytest.importorskip(backend)
    xp = pytest.importorskip("jax.numpy") if backend == "jax" else module
    compiled = compile_spec({
        "kind": "expr",
        "state": ["x", "y"],
        "equations": {
            "x": "np.logaddexp(x, x)",
            "y": "np.exp(-np.logaddexp(0.0, -y))",
        },
    })
    state = xp.asarray([-1000.0, 0.0])
    out = compiled.eval_fn(0.0, state)
    np.testing.assert_allclose(
        out,
        [-1000.0 + math.log(2.0), 0.5],
        rtol=2e-7,
    )
