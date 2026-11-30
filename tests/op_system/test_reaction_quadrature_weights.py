"""Reaction propensities whose rate integrates over a continuous axis (#365)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_system import compile_spec

_COORDS = [0.0, 1.0, 3.0]
# Trapezoidal weights for the non-uniform coordinates above.
_WEIGHTS = np.array([0.5, 1.5, 1.0])


def _spec() -> dict[str, Any]:
    return {
        "kind": "transitions",
        "axes": [{"name": "age", "type": "continuous", "coords": _COORDS}],
        "state": ["S[age]", "I[age]"],
        "aliases": {"foi": "beta * apply_along(I[age:a], age=a)"},
        "transitions": [
            {"name": "infect", "from": "S[age]", "to": "I[age]", "rate": "foi"},
        ],
    }


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_integrate_kernel_rate_propensity_uses_trapezoidal_weights(
    backend: str,
) -> None:
    """The reaction path binds the same quadrature weights as the RHS."""
    xp = (
        np
        if backend == "numpy"
        else pytest.importorskip("jax.numpy" if backend == "jax" else "torch")
    )
    reaction = compile_spec(_spec()).reactions[0]
    s = np.array([10.0, 20.0, 30.0])
    i = np.array([1.0, 2.0, 4.0])
    state = {"S": xp.asarray(s), "I": xp.asarray(i)}
    expected = 0.1 * float(_WEIGHTS @ i) * s

    got = reaction.propensity_fn(0.0, state, beta=0.1)

    np.testing.assert_allclose(np.asarray(got), expected)
    if backend == "jax":
        jax = pytest.importorskip("jax")
        jitted = jax.jit(lambda y: reaction.propensity_fn(0.0, y, beta=0.1))(state)
        np.testing.assert_allclose(np.asarray(jitted), expected)


def test_integrate_kernel_rate_propensity_matches_rhs() -> None:
    """The reaction's flow equals the RHS loss from its source state."""
    compiled = compile_spec(_spec())
    reaction = compiled.reactions[0]
    s = np.array([10.0, 20.0, 30.0])
    i = np.array([1.0, 2.0, 4.0])
    propensity = np.asarray(reaction.propensity_fn(0.0, {"S": s, "I": i}, beta=0.1))

    y = np.concatenate([s, i])
    rhs = np.asarray(compiled.eval_fn(0.0, y, beta=0.1))

    np.testing.assert_allclose(rhs[:3], -propensity)
    np.testing.assert_allclose(rhs[3:], propensity)
