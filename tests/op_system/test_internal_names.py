"""Results do not depend on the names of parameters, aliases and states."""

from __future__ import annotations

import numpy as np
import pytest

from op_system import compile_spec
from op_system._errors import InvalidRhsSpecError
from op_system.numba import compile_numba

AXES = [{"name": "a", "coords": ["x", "y", "z"]}]
PA = np.array([0.2, 0.5, 0.9])
STATE = np.array([0.3, 0.5, 0.7, 1.1, 1.3, 1.9, 2.0])

# ``name + "_buf"`` was the array of a state, alias or parameter.
NAMES = ["U_buf", "Z_buf", "pa_buf", "q_buf", "r_buf", "k_buf"]


def _equations(name: str) -> dict[str, object]:
    shared = "(sum_over(pa[a:i]*U[a:i], a=i) + k)"
    return {
        "kind": "expr",
        "axes": AXES,
        "state": ["U[a]", "W[a]", "Z"],
        "aliases": {"q[a]": f"pa[a]*{name}", "r": f"k*{name} + Z"},
        "equations": {
            "U[a]": f"{shared}*U[a]*{name} + q[a]*r",
            "W[a]": f"{shared}*W[a] - {name}*r",
            "Z": f"{name}*Z",
        },
        "observables": {"o": {"expr": f"{name}*pa[a]*U[a]", "axes": ["a"]}},
    }


def _expected() -> np.ndarray:
    u, w, z = STATE[:3], STATE[3:6], STATE[6]
    value, k = 1.3, 0.7
    shared, r = PA @ u + k, k * value + z
    result: np.ndarray = np.r_[
        shared * u * value + PA * value * r, shared * w - value * r, value * z
    ]
    return result


@pytest.mark.parametrize("name", NAMES)
def test_equations_with_a_parameter_named_like_an_internal_array(name: str) -> None:
    """The derivative, its structured form and an observable use the parameter."""
    compiled = compile_spec(_equations(name))
    params = {"pa": PA, "k": 0.7, name: 1.3}
    np.testing.assert_allclose(
        compiled.eval_fn(0.0, STATE, **params), _expected(), rtol=1e-13
    )
    states = {"U": STATE[:3], "W": STATE[3:6], "Z": np.asarray(STATE[6])}
    assert compiled.pytree_eval_fn is not None
    result = compiled.pytree_eval_fn(0.0, states, **params)
    np.testing.assert_allclose(
        np.r_[result["U"], result["W"], result["Z"]], _expected(), rtol=1e-13
    )


@pytest.mark.parametrize("name", ["U_buf", "pa_buf"])
def test_native_equations_with_such_a_parameter(name: str) -> None:
    """Native code binds the same names."""
    pytest.importorskip("numba")
    native = compile_numba(compile_spec(_equations(name)))
    state = native.pack_state({"U": STATE[:3], "W": STATE[3:6], "Z": STATE[6]})
    params = native.pack_parameters({"pa": PA, "k": 0.7, name: 1.3})
    np.testing.assert_allclose(
        native.evaluate(0.0, state, params), _expected(), rtol=1e-13
    )


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("name", ["_cse0", "_cse1"])
def test_a_parameter_named_like_a_shared_subexpression(
    name: str, *, native: bool
) -> None:
    """Equations over the same axes compute their shared terms once."""
    shared = "(sum_over(pa[a:i], a=i) + k)"
    compiled = compile_spec({
        "kind": "expr",
        "axes": AXES,
        "state": ["U[a]", "W[a]"],
        "equations": {
            "U[a]": f"{shared}*U[a]*{name}",
            "W[a]": f"{shared}*W[a] - {name}",
        },
    })
    u, w = STATE[:3], STATE[3:6]
    params = {"pa": PA, "k": 0.7, name: 1.3}
    if native:
        pytest.importorskip("numba")
        rhs = compile_numba(compiled)
        result = rhs.evaluate(
            0.0, rhs.pack_state({"U": u, "W": w}), rhs.pack_parameters(params)
        )
    else:
        result = compiled.eval_fn(0.0, STATE[:6], **params)
    expected = np.r_[2.3 * u * 1.3, 2.3 * w - 1.3]
    np.testing.assert_allclose(result, expected, rtol=1e-13)


def test_scalar_equations_with_a_parameter_named_like_a_shared_term() -> None:
    """Models without axes share terms under another name."""
    name = "__op_system_cse_0"
    compiled = compile_spec({
        "kind": "expr",
        "state": ["X", "Y"],
        "equations": {"X": f"-(k*X*Y)*{name}", "Y": f"(k*X*Y) - {name}"},
    })
    result = compiled.eval_fn(0.0, np.array([3.0, 4.0]), k=0.5, **{name: 2.0})
    np.testing.assert_allclose(result, [-12.0, 4.0], rtol=1e-13)


@pytest.mark.parametrize(
    ("state", "equation", "observable"),
    [
        ("U[a]", "U_op_system_buffer*U[a]", "U[a]"),
        ("U_op_system_buffer[a]", "-U_op_system_buffer[a]", "pa[a]"),
        ("U[a]", "-U[a]", "U_op_system_buffer*U[a]"),
    ],
)
def test_the_names_of_internal_arrays_are_refused(
    state: str, equation: str, observable: str
) -> None:
    """They would be read in place of the parameter or state."""
    spec = {
        "kind": "expr",
        "axes": AXES,
        "state": [state],
        "equations": {state: equation},
        "observables": {"o": {"expr": observable, "axes": ["a"]}},
    }
    with pytest.raises(InvalidRhsSpecError, match="reserved"):
        compile_spec(spec)


@pytest.mark.parametrize("name", ["S_buf", "pa_buf", "other"])
def test_propensity_with_such_a_parameter(name: str) -> None:
    """A reaction binds its own arrays."""
    compiled = compile_spec({
        "kind": "transitions",
        "axes": AXES,
        "state": ["S[a]", "I[a]"],
        "transitions": [
            {"name": "infect", "from": "S[a]", "to": "I[a]", "rate": f"{name}*pa[a]"}
        ],
    })
    states = {"S": STATE[:3], "I": STATE[3:6]}
    (reaction,) = compiled.reactions
    np.testing.assert_allclose(
        np.asarray(reaction.propensity_fn(0.0, states, pa=PA, **{name: 1.3})),
        1.3 * PA * STATE[:3],
        rtol=1e-13,
    )


def test_states_named_like_the_array_of_another_state() -> None:
    """A model can have a compartment and its buffer."""
    compiled = compile_spec({
        "kind": "expr",
        "axes": AXES,
        "state": ["C[a]", "C_buf[a]", "D", "D_buf"],
        "equations": {
            "C[a]": "C_buf[a] - k*C[a]",
            "C_buf[a]": "k*C[a]*D_buf",
            "D": "D_buf - D",
            "D_buf": "sum_over(C_buf[a:i], a=i)*D",
        },
    })
    c, buffer, d, d_buffer = STATE[:3], STATE[3:6], 2.0, 0.4
    result = compiled.eval_fn(0.0, np.r_[c, buffer, d, d_buffer], k=0.7)
    expected = np.r_[
        buffer - 0.7 * c, 0.7 * c * d_buffer, d_buffer - d, buffer.sum() * d
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-13)
