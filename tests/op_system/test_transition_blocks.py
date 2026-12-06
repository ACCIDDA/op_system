"""Factorized transition states retain scalar and mapped state bindings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_system import array_namespace, compile_spec

if TYPE_CHECKING:
    from op_system import PytreeEvalFn, StateDict


def _spec(kind: str, *, retain_age: bool, alias: bool) -> dict[str, Any]:
    axes = [{"name": "g", "coords": ["a", "b"]}]
    suffix = "[g]"
    if retain_age:
        axes.append({"name": "age", "coords": ["young", "old"]})
        suffix = "[g,age]"
    rate = f"beta * I{suffix}"
    spec: dict[str, Any] = {
        "kind": kind,
        "axes": axes,
        "factorize_axes": ["g"],
        "state": [f"S{suffix}", f"I{suffix}"],
    }
    if alias:
        spec["aliases"] = {f"force{suffix}": rate}
        rate = f"force{suffix}"
    if kind == "transitions":
        spec["transitions"] = [{"from": f"S{suffix}", "to": f"I{suffix}", "rate": rate}]
    else:
        flow = f"({rate}) * S{suffix}"
        spec["equations"] = {f"S{suffix}": f"-({flow})", f"I{suffix}": flow}
    return spec


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("retain_age", [False, True])
@pytest.mark.parametrize("alias", [False, True])
def test_transition_blocks_match_independent_flows(
    backend: str, *, retain_age: bool, alias: bool
) -> None:
    """Each block agrees with hand-calculated mass action and full evaluation."""
    xp: Any = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    s = np.array([[0.9, 0.8], [0.6, 0.5]]) if retain_age else np.array([0.9, 0.6])
    i = np.array([[0.1, 0.2], [0.4, 0.5]]) if retain_age else np.array([0.1, 0.4])
    beta = np.array([0.5, 0.25])
    expected = beta[:, None] * s * i if retain_age else beta * s * i
    for kind in ("transitions", "expr"):
        compiled = compile_spec(_spec(kind, retain_age=retain_age, alias=alias))
        block = compiled.block_pytree_eval_fn
        assert block is not None
        full_state = xp.asarray(np.concatenate((s.ravel(), i.ravel())))
        # A shared scalar parameter in each full model, and a different parameter
        # for each mapped block, exercise both binding recipes independently.
        for lane in range(2):
            y = {"S": xp.asarray(s[lane]), "I": xp.asarray(i[lane])}
            result = block(0.0, y, beta=xp.asarray(beta[lane]))
            full = compiled.eval_fn(0.0, full_state, beta=xp.asarray(beta[lane]))
            full_s = np.asarray(full)[: s.size].reshape(s.shape)
            full_i = np.asarray(full)[s.size :].reshape(i.shape)
            for name, sign, full_values in (("S", -1, full_s), ("I", 1, full_i)):
                np.testing.assert_allclose(result[name], sign * expected[lane])
                np.testing.assert_allclose(result[name], full_values[lane])
                assert result[name].shape == y[name].shape
                assert result[name].dtype == y[name].dtype
                assert array_namespace(result[name]) is array_namespace(y[name])

        if backend == "jax":
            jax = pytest.importorskip("jax")

            def evaluate(
                state: StateDict, local_beta: object, operation: PytreeEvalFn = block
            ) -> StateDict:
                return operation(0.0, state, beta=local_beta)

            mapped = jax.jit(jax.vmap(evaluate))(
                {"S": xp.asarray(s), "I": xp.asarray(i)}, xp.asarray(beta)
            )
            np.testing.assert_allclose(mapped["S"], -expected)
            np.testing.assert_allclose(mapped["I"], expected)
