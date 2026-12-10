"""Declared edge supports against independent matrix equations and native AD."""

from __future__ import annotations

import copy
import runpy
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_system import Array, StructuralModelIdentity, array_namespace, compile_spec
from op_system._errors import InvalidRhsSpecError, UnsupportedFeatureError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_PAIRS = ((0, 1), (0, 3), (1, 4), (2, 2), (4, 0))


def _spec(*, sparse: bool) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "kind": "transitions",
        "axes": [
            {"name": "loc", "coords": ["a", "b"]},
            {"name": "vax", "coords": ["u", "v"]},
            {"name": "imm", "coords": [f"x{i}" for i in range(5)]},
        ],
        "state": ["X[loc,vax,imm]"],
        "transitions": [
            {
                "from": "X[loc,vax=u,imm:i]",
                "to": "X[loc,vax=v,imm:j]",
                "rate": "nu[loc] * K[imm:i,imm:j]",
            },
            {
                "from": "X[loc,vax,imm:i]",
                "to": "X[loc,vax,imm:j]",
                "rate": "w[loc] * K[imm:i,imm:j]",
            },
        ],
    }
    if sparse:
        spec["sparse_routing"] = {
            "K": {
                "indices": ["imm", "imm"],
                "edge_axis": "K_edge",
                "support": [[f"x{i}", f"x{j}"] for i, j in _PAIRS],
            }
        }
    return spec


def _reference(state: object, edges: object) -> np.ndarray:
    values = np.asarray(state, dtype=float)
    result = np.zeros_like(values)
    for edge, (source, target) in zip(np.asarray(edges), _PAIRS, strict=True):
        vaccination = np.array([0.2, 0.4]) * edge * values[:, 0, source]
        result[:, 0, source] -= vaccination
        result[:, 1, target] += vaccination
        waning = np.array([0.3, 0.5])[:, None] * edge * values[:, :, source]
        result[:, :, source] -= waning
        result[:, :, target] += waning
    return result


@contextmanager
def _backend(name: str) -> Iterator[Any]:
    module = np if name == "numpy" else pytest.importorskip(name)
    if name == "jax":
        enable = getattr(module, "enable_x64", None)
        if enable is None:
            enable = module.experimental.enable_x64
        with enable():
            yield import_module("jax.numpy")
    else:
        yield module


def _host(value: object) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if detach is not None:
        value = detach().cpu().numpy()
    return np.asarray(value)


def _native_derivatives(
    backend: str, evaluate: Callable[[Array], Array], values: Array
) -> tuple[Array, Array]:
    """Compute native AD directions, or an independent NumPy difference control.

    Returns:
        Forward and reverse directional outputs.
    """
    xp = array_namespace(values)
    direction, adjoint = np.arange(1.0, 6.0) / 10, np.arange(1.0, 21.0) / 20
    if backend == "jax":
        jax = import_module("jax")
        _, jvp = jax.jvp(evaluate, (values,), (xp.asarray(direction),))
        _, pullback = jax.vjp(evaluate, values)
        vjp = pullback(xp.asarray(adjoint))[0]
        np.testing.assert_allclose(
            _host(jax.jit(evaluate)(values)), _host(evaluate(values)), atol=2e-15
        )
    elif backend == "torch":
        torch = import_module("torch")
        _, jvp = torch.autograd.functional.jvp(evaluate, values, xp.asarray(direction))
        _, vjp = torch.autograd.functional.vjp(evaluate, values, xp.asarray(adjoint))
    else:
        values = _host(values)
        step = 1e-5
        jvp = (
            _host(evaluate(values + step * direction))
            - _host(evaluate(values - step * direction))
        ) / (2 * step)
        vjp = np.array([
            adjoint
            @ (
                _host(evaluate(values + step * row))
                - _host(evaluate(values - step * row))
            )
            / (2 * step)
            for row in np.eye(5)
        ])
    return jvp, vjp


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_native_edge_rhs_flat_pytree_and_directional_derivatives(backend: str) -> None:
    """Static edges, self-routing and vax transfers match independent linear fluxes."""
    dense = compile_spec(_spec(sparse=False))
    sparse = compile_spec(_spec(sparse=True))
    state = np.arange(1.0, 21.0).reshape(2, 2, 5) / 20
    edges = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    matrix = np.zeros((5, 5))
    for pair, value in zip(_PAIRS, edges, strict=True):
        matrix[pair] = value
    with _backend(backend) as xp:
        native = xp.asarray(state, dtype=xp.float64)
        values = xp.asarray(edges, dtype=xp.float64)
        params = {
            "nu": xp.asarray([0.2, 0.4], dtype=xp.float64),
            "w": xp.asarray([0.3, 0.5], dtype=xp.float64),
        }
        sparse_pytree = sparse.pytree_eval_fn
        assert sparse_pytree is not None
        assert dense.pytree_eval_fn is not None

        def evaluate(weights: Array) -> Array:
            return sparse_pytree(0.0, {"X": native}, K=weights, **params)["X"].reshape(
                -1
            )

        actual = evaluate(values)
        np.testing.assert_allclose(
            _host(actual), _reference(state, edges).reshape(-1), atol=2e-15
        )
        np.testing.assert_allclose(
            _host(
                dense.pytree_eval_fn(
                    0.0, {"X": native}, K=xp.asarray(matrix, dtype=xp.float64), **params
                )["X"]
            ),
            _host(actual).reshape(state.shape),
            atol=2e-15,
        )
        np.testing.assert_allclose(
            _host(sparse.eval_fn(0.0, native.reshape(-1), K=values, **params)),
            _host(actual),
            atol=2e-15,
        )
        assert float(_host(actual).sum()) == pytest.approx(0.0, abs=2e-15)
        jvp, vjp = _native_derivatives(backend, evaluate, values)
        expected_jvp = _reference(state, np.arange(1.0, 6.0) / 10).reshape(-1)
        expected_vjp = np.array([
            (np.arange(1.0, 21.0) / 20) @ _reference(state, row).reshape(-1)
            for row in np.eye(5)
        ])
        np.testing.assert_allclose(_host(jvp), expected_jvp, rtol=1e-9, atol=2e-11)
        np.testing.assert_allclose(_host(vjp), expected_vjp, rtol=1e-9, atol=2e-11)
    assert dict(sparse.meta["shaped_params"])["K"] == ("K_edge",)
    assert sparse.meta["op_system_sparse_routing"]["K"]["support"][0] == ("x0", "x1")


def test_support_is_structural_and_does_not_depend_on_runtime_zeros() -> None:
    """Support order changes the model identity; zero edge values remain valid."""
    spec = _spec(sparse=True)
    compiled = compile_spec(spec)
    identity = StructuralModelIdentity.from_compiled(compiled)
    changed = copy.deepcopy(spec)
    changed["sparse_routing"]["K"]["support"].reverse()
    other = compile_spec(changed)
    assert StructuralModelIdentity.from_compiled(other) != identity
    np.testing.assert_array_equal(
        compiled.eval_fn(0.0, np.ones(20), K=np.zeros(5), nu=np.ones(2), w=np.ones(2)),
        np.zeros(20),
    )
    assert spec["axes"][-1]["name"] == "imm"  # Caller input is not rewritten.


@pytest.mark.parametrize(
    "rate",
    [
        "K[imm:i,imm:j]+1",
        "K[imm:i,imm:j]**2",
        "K[imm:i,imm:j]*K[imm:i,imm:j]",
        "K[imm:j,imm:i]",
        "K[imm:i,imm:j]*nu[imm:i]",
        "K[imm:i,imm:j]*imm",
    ],
)
def test_non_linear_or_ambiguous_sparse_contracts_are_refused(rate: str) -> None:
    """Nonzero off-support laws cannot silently become sparse edge models."""
    spec = _spec(sparse=True)
    spec["transitions"][0]["rate"] = rate
    with pytest.raises(UnsupportedFeatureError, match="static sparse"):
        compile_spec(spec)


@pytest.mark.parametrize(
    "support", [[], [["x0", "x1"], ["x0", "x1"]], [["absent", "x1"]]]
)
def test_invalid_support_is_refused(support: list[Any]) -> None:
    """Empty, duplicate and unknown-coordinate declarations are rejected."""
    spec = _spec(sparse=True)
    spec["sparse_routing"]["K"]["support"] = support
    with pytest.raises(InvalidRhsSpecError, match="sparse_routing"):
        compile_spec(spec)


@pytest.mark.parametrize("pytree", [False, True])
def test_edge_parameters_require_exact_shape(*, pytree: bool) -> None:
    """An equal-size column buffer cannot silently change the edge contract."""
    compiled = compile_spec(_spec(sparse=True))
    params = {"K": np.ones((5, 1)), "nu": np.ones(2), "w": np.ones(2)}
    if pytree:
        assert compiled.pytree_eval_fn is not None
        with pytest.raises(ValueError, match=r"sparse edge parameter.*exact shape"):
            compiled.pytree_eval_fn(0.0, {"X": np.ones((2, 2, 5))}, **params)
    else:
        with pytest.raises(ValueError, match=r"sparse edge parameter.*exact shape"):
            compiled.eval_fn(0.0, np.ones(20), **params)


@pytest.mark.parametrize(
    "block", ["aliases", "observables", "initial_state", "operators"]
)
def test_edge_matrix_reuse_outside_routes_is_refused(block: str) -> None:
    """An edge declaration cannot silently reinterpret a dense matrix consumer."""
    spec = _spec(sparse=True)
    spec[block] = {"outside": "K[imm,imm]"}
    with pytest.raises(UnsupportedFeatureError, match=block):
        compile_spec(spec)


def test_manufactured_sparse_trajectory_example() -> None:
    """Both compiled routes match an independent matrix exponential trajectory."""
    runpy.run_path(str(Path(__file__).parents[2] / "examples/static_sparse_routing.py"))


def test_continuous_sparse_routing_is_refused() -> None:
    """The bounded support contract does not reinterpret quadrature measures."""
    spec = _spec(sparse=True)
    spec["axes"][-1] = {"name": "imm", "type": "continuous", "coords": [0, 1, 2, 3, 4]}
    with pytest.raises(InvalidRhsSpecError, match="discrete"):
        compile_spec(spec)


def test_nested_operator_matrix_reuse_is_refused() -> None:
    """Legacy meta placement cannot bypass the edge-only parameter boundary."""
    spec = _spec(sparse=True)
    spec["meta"] = {"operators": [{"parameter": "K"}]}
    with pytest.raises(UnsupportedFeatureError, match="operators"):
        compile_spec(spec)
