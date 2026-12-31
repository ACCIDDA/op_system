"""CPU conformance controls with optional Array API extensions disabled."""

from __future__ import annotations

import numpy as np
import pytest

from op_system import array_namespace, compile_spec

strict = pytest.importorskip("array_api_strict")


@pytest.mark.parametrize("version", ["2024.12", "2025.12"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_strict_shaped_rhs_and_observables(version: str, dtype: str) -> None:
    """Independent two-group transfers conserve each group's population."""
    with strict.ArrayAPIStrictFlags(
        api_version=version,
        enabled_extensions=(),
        boolean_indexing=False,
        data_dependent_shapes=False,
    ):
        compiled = compile_spec({
            "kind": "expr",
            "axes": [{"name": "g", "coords": ["a", "b"]}],
            "state": ["S[g]", "I[g]"],
            "equations": {
                "S[g]": "-beta[g]*S[g]+gamma*I[g]",
                "I[g]": "beta[g]*S[g]-gamma*I[g]",
            },
            "observables": {
                "field": {"expr": "S[g]+I[g]", "axes": ["g"]},
                "total": {
                    "expr": "S[g]+I[g]",
                    "reduction": {"kind": "sum", "axes": ["g"]},
                },
            },
        })
        native_dtype = getattr(strict, dtype)
        state = strict.asarray([3.0, 5.0, 1.0, 2.0], dtype=native_dtype)
        params = {
            "beta": strict.asarray([0.4, 0.2], dtype=native_dtype),
            "gamma": strict.asarray(0.1, dtype=native_dtype),
        }
        flat = compiled.eval_fn(0.0, state, **params)
        assert compiled.pytree_eval_fn is not None
        structured = compiled.pytree_eval_fn(
            0.0, {"S": state[:2], "I": state[2:]}, **params
        )
        field = compiled.observables["field"].eval_fn(0.0, state)
        total = compiled.observables["total"].eval_fn(0.0, state)
        for value, expected in (
            (flat, [-1.1, -0.8, 1.1, 0.8]),
            (structured["S"], [-1.1, -0.8]),
            (structured["I"], [1.1, 0.8]),
            (field, [4.0, 7.0]),
            (total, 11.0),
        ):
            assert array_namespace(value) is strict
            assert getattr(value, "dtype", None) == native_dtype
            assert getattr(value, "device", None) == state.device
            assert getattr(value, "shape", None) == np.shape(expected)
            np.testing.assert_allclose(np.asarray(value), expected, rtol=3e-6)
        np.testing.assert_array_equal(np.asarray(state), [3.0, 5.0, 1.0, 2.0])
        np.testing.assert_allclose(np.asarray(params["beta"]), [0.4, 0.2], rtol=3e-6)
        np.testing.assert_allclose(np.asarray(params["gamma"]), 0.1, rtol=3e-6)
