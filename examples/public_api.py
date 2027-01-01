"""Inspect, exchange and check compiler artifacts without running a solver.

This companion exercises public inspection methods omitted by the shorter
authoring guides. It uses known two-state fluxes, scalar decay derivatives and
coordinate round trips. Those controls do not certify arbitrary model accuracy.
"""

from __future__ import annotations

import json
import runpy
import tempfile
from pathlib import Path

import numpy as np

import op_system as ops
from op_system.validate import main as validate_main
from op_system.validate import specs_from_file

ROOT = Path(__file__).resolve().parents[1]


def _inspect_artifacts() -> None:
    """Inspect and round-trip a transfer model without changing its arrays."""
    specification = {
        "kind": "transitions",
        "state": ["x", "z"],
        "transitions": [{"name": "transfer", "from": "x", "to": "z", "rate": "k"}],
        "observables": {"total": {"expr": "x+z"}},
    }
    normalized = ops.normalize_transitions_rhs(specification)
    assert normalized.observables_ir  # ruff: ignore[assert] - retained diagnostic metadata
    model = ops.compile_rhs(normalized)
    state = np.asarray([2.0, 0.0])
    np.testing.assert_allclose(model.bind({"k": 0.5})(0.0, state), [-1.0, 1.0])
    assert model.impulse_times == ()  # ruff: ignore[assert] - known-answer example
    assert ops.validate_spec(specification).ok  # ruff: ignore[assert] - known-answer example
    assert model.reactions[0].reactants[0].order == 1  # ruff: ignore[assert] - known-answer example
    dependency = ops.dependency_structure(model)
    assert dependency.state is not None  # ruff: ignore[assert] - known-answer example
    assert dependency.state.edge_count == 2  # ruff: ignore[assert] - known-answer example
    assert dependency.state.to_dict()["rows"] == [[0], [0]]  # ruff: ignore[assert] - known-answer example
    assert json.loads(dependency.to_json())["status"] == "reported"  # ruff: ignore[assert] - known-answer example
    identity = ops.StructuralModelIdentity.from_compiled(model)
    assert ops.StructuralModelIdentity.from_json(identity.to_json()) == identity  # ruff: ignore[assert] - known-answer example
    assert isinstance(ops.structural_model_json(model), str)  # ruff: ignore[assert] - known-answer example
    portable = ops.export_ir(model)
    decoded = ops.PortableIR.from_json(portable.to_json(), expected=identity).decode()
    assert decoded["state_names"] == ("x", "z")  # ruff: ignore[assert] - known-answer example
    records = decoded["state_templates"]
    assert isinstance(records, tuple)  # ruff: ignore[assert] - known-answer example
    assert isinstance(records[0], ops.IRRecord)  # ruff: ignore[assert] - known-answer example
    assert records[0].field("base") == "x"  # ruff: ignore[assert] - known-answer example
    balances = ops.reaction_balances(model)
    assert balances.fully_covered  # ruff: ignore[assert] - known-answer example
    assert all(law.closed for law in balances.laws)  # ruff: ignore[assert] - known-answer example
    independent = ops.compile_spec({
        "state": ["X[group]"],
        "axes": [{"name": "group", "coords": ["a", "b"]}],
        "factorize_axes": ["group"],
        "equations": {"X[group]": "-rate*X[group]"},
    })
    assert independent.block_axes[0].name == "group"  # ruff: ignore[assert] - known-answer example
    block = ops.dependency_structure(independent).block_axes[0]
    assert block.name == "group"  # ruff: ignore[assert] - known-answer example
    assert block.size == 2  # ruff: ignore[assert] - known-answer example


def _derivatives_and_coordinates() -> None:
    """Check native dense actions and explicit coordinate maps against decay."""
    decay_spec = {"kind": "expr", "state": ["x"], "equations": {"x": "-k*x"}}
    decay = ops.compile_rhs(ops.normalize_expr_rhs(decay_spec))
    derivative = ops.symbolic_derivatives(decay)
    y = np.asarray([2.0])
    direction = np.asarray([3.0])
    np.testing.assert_allclose(derivative.evaluate(0.0, y, k=0.5).state, [[-0.5]])
    np.testing.assert_allclose(derivative.jvp(0.0, y, direction, k=0.5), [-1.5])
    np.testing.assert_allclose(derivative.vjp(0.0, y, direction, k=0.5), [-1.5])
    assert isinstance(ops.julia_rhs(decay), str)  # ruff: ignore[assert] - known-answer example
    assert ops.export_julia(decay).rational  # ruff: ignore[assert] - known-answer example
    expression = ops.ExpressionString("-k*x")
    assert expression.names == frozenset({"k", "x"})  # ruff: ignore[assert] - known-answer example
    assert expression.as_ir() == expression.as_lowered_ir()  # ruff: ignore[assert] - known-answer example

    # A coordinate request is explicit and does not replace the natural model.
    transformed = ops.compile_spec({
        **decay_spec,
        "state_metadata": {"x": {"scale": "log"}},
    })
    view = transformed.coordinate_view()
    assert view.state_names == ("x",)  # ruff: ignore[assert] - known-answer example
    assert view.param_names == ("k",)  # ruff: ignore[assert] - known-answer example
    encoded = view.encode(y)
    assert bool(view.encode_native(y).valid)  # ruff: ignore[assert] - known-answer example
    assert bool(view.decode_native(encoded).valid)  # ruff: ignore[assert] - known-answer example
    np.testing.assert_allclose(view.decode(encoded), y)
    np.testing.assert_allclose(view.decode_checked(encoded), y)
    tree = view.encode_pytree_native({"x": np.asarray(2.0)})
    assert bool(tree.valid)  # ruff: ignore[assert] - known-answer example
    natural = view.decode_pytree_native(tree.state)
    assert bool(natural.valid)  # ruff: ignore[assert] - known-answer example
    np.testing.assert_allclose(natural.state["x"], 2.0)
    np.testing.assert_allclose(view.bind({"k": 0.5})(0.0, encoded), [-0.5])
    with np.errstate(divide="ignore", invalid="ignore"):
        invalid = view.encode_native(np.asarray([0.0]))
    assert not bool(invalid.valid)  # ruff: ignore[assert] - known-answer example


def _kernels_and_diagnostics() -> None:
    """Distinguish concrete validation from traced generators and failed reports."""
    kernel = np.asarray([[0.0, 0.5], [0.25, 0.0]])
    assert not ops.validate_jump_integral_kernel(kernel, axis_type="ordinal")  # ruff: ignore[assert] - known-answer example
    generator = ops.jump_integral_generator(kernel, axis_type="ordinal")
    assert not ops.validate_axis_kernel_matrix(generator, form="generator")  # ruff: ignore[assert] - known-answer example
    values = np.asarray([2.0, 4.0])
    np.testing.assert_allclose(
        ops.axis_kernel_generator_rhs(values, generator, axis=0), [0, 0]
    )
    np.testing.assert_allclose(
        ops.jump_integral_rhs(values, kernel, axis=0, axis_type="ordinal"), [0, 0]
    )
    stochastic = np.asarray([[0.5, 0.5], [0.25, 0.75]])
    assert not ops.validate_axis_kernel_matrix(stochastic, form="stochastic")  # ruff: ignore[assert] - known-answer example
    np.testing.assert_allclose(ops.axis_kernel_redistribute(values, stochastic), [0, 0])
    np.testing.assert_allclose(ops.array_namespace(values).sum(values), 6.0)
    assert ops.validate_axis_kernel_matrix(np.eye(2), form="generator")  # ruff: ignore[assert] - known-answer example

    # Actual validation failures retain stage and shape diagnostics.
    failed = ops.validate_spec({
        "kind": "transitions",
        "axes": [{"name": "imm", "type": "ordinal", "coords": ["x0", "x1"]}],
        "state": ["X[imm]", "C", "D"],
        "transitions": [
            {"from": "X[imm=x1]", "to": "X[imm=x0]", "rate": "k * X[imm]"},
            # A flow between scalars cannot depend on an axis.
            {"from": "C", "to": "D", "rate": "h[imm]"},
        ],
    })
    assert not failed.ok  # ruff: ignore[assert] - known-answer example
    assert failed.shape_groups["X"]  # ruff: ignore[assert] - known-answer example
    assert sum(group.cells for group in failed.shape_groups["X"]) == 2  # ruff: ignore[assert] - known-answer example
    decay_spec = {"kind": "expr", "state": ["x"], "equations": {"x": "-k*x"}}
    with tempfile.TemporaryDirectory(prefix="op-system-api-") as directory:
        path = Path(directory) / "decay.json"
        path.write_text(json.dumps(decay_spec), encoding="utf-8")
        assert specs_from_file(path)[0][1] == decay_spec  # ruff: ignore[assert] - known-answer example
        assert validate_main([str(path), "--json"]) == 0  # ruff: ignore[assert] - known-answer example


def main() -> None:
    """Check array ownership, inspection methods and explicit diagnostic failures."""
    _inspect_artifacts()
    _derivatives_and_coordinates()
    _kernels_and_diagnostics()
    # These files are also the literal sources included in their public guides.
    runpy.run_path(str(ROOT / "examples/scaling_gauges.py"))
    runpy.run_path(str(ROOT / "examples/log_state_coordinates.py"))
    print(  # ruff: ignore[print] - visible example output
        json.dumps({
            "transfer_rhs": [-1.0, 1.0],
            "decay_jvp": [-1.5],
            "invalid_domain_retained": True,
        })
    )


if __name__ == "__main__":
    main()
