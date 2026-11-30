"""Reaction propensities whose rate integrates over a continuous axis (#365)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_system import compile_spec

if TYPE_CHECKING:
    from types import ModuleType

_COORDS = [0.0, 1.0, 3.0]
# Trapezoidal weights for the non-uniform coordinates above.
_WEIGHTS = np.array([0.5, 1.5, 1.0])


def _spec(foi: str = "beta * apply_along(I[age:a], age=a)") -> dict[str, Any]:
    return {
        "kind": "transitions",
        "axes": [{"name": "age", "type": "continuous", "coords": _COORDS}],
        "state": ["S[age]", "I[age]"],
        "aliases": {"foi": foi},
        "transitions": [
            {"name": "infect", "from": "S[age]", "to": "I[age]", "rate": "foi"},
        ],
    }


def _xp(backend: str) -> ModuleType:
    return (
        np
        if backend == "numpy"
        else pytest.importorskip("jax.numpy" if backend == "jax" else "torch")
    )


@pytest.mark.parametrize(
    "foi",
    [
        "beta * apply_along(I[age:a], age=a)",
        "beta * apply_along(I[age:a], age=a, kernel=integrate)",
    ],
    ids=["default", "explicit"],
)
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_integrate_kernel_rate_propensity_uses_trapezoidal_weights(
    backend: str, foi: str
) -> None:
    """The reaction path binds the same quadrature weights as the RHS."""
    xp = _xp(backend)
    reaction = compile_spec(_spec(foi)).reactions[0]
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


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_integrate_kernel_rate_propensity_over_one_of_two_axes(backend: str) -> None:
    """Integrating over age only keeps a per-location force of infection."""
    xp = _xp(backend)
    spec: dict[str, Any] = {
        "kind": "transitions",
        "axes": [
            {"name": "age", "type": "continuous", "coords": _COORDS},
            {"name": "loc", "coords": ["a", "b"]},
        ],
        "state": ["S[age, loc]", "I[age, loc]"],
        "aliases": {"foi[loc]": "beta * apply_along(I[age:a, loc], age=a)"},
        "transitions": [
            {
                "name": "infect",
                "from": "S[age, loc]",
                "to": "I[age, loc]",
                "rate": "foi[loc]",
            },
        ],
    }
    reaction = compile_spec(spec).reactions[0]
    s = np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]])
    i = np.array([[1.0, 5.0], [2.0, 0.0], [4.0, 1.0]])
    expected = 0.1 * (_WEIGHTS @ i)[None, :] * s

    got = reaction.propensity_fn(
        0.0, {"S": xp.asarray(s), "I": xp.asarray(i)}, beta=0.1
    )

    np.testing.assert_allclose(np.asarray(got), expected)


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
