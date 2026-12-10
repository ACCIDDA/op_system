"""Compare natural, log and gauge-fixed views of a positive transfer model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from op_system import (
    StructuralModelIdentity,
    compile_spec,
    export_latex,
    export_transition_diagram,
    normalize_rhs,
)

SPEC = {
    "kind": "transitions",
    "state": ["x", "y"],
    "state_metadata": {"x": {"scale": "log"}, "y": {"scale": "log"}},
    "transitions": [{"from": "x", "to": "y", "rate": "rate"}],
    "observables": {"fraction": {"expr": "x/K"}},
    "gauges": [{"name": "units", "states": {"x": 1, "y": 1}, "parameters": {"K": 1}}],
}


def main(directory: Path) -> None:
    """Retain rendered views and independent derivative/observable controls.

    Raises:
        RuntimeError: The declared gauge map is absent or rejects positive input.
    """
    directory.mkdir(parents=True, exist_ok=False)
    model = compile_spec(SPEC)
    physical = np.array([6.0, 3.0])
    parameters = {"rate": 0.5, "K": 12.0}
    derivative = np.array([-3.0, 3.0])
    np.testing.assert_allclose(model.eval_fn(0, physical, **parameters), derivative)
    view = model.coordinate_view()
    encoded = view.encode(physical)
    np.testing.assert_allclose(view.bind(parameters)(0, encoded), [-0.5, 1.0])
    np.testing.assert_allclose(
        view.observables["fraction"].eval_fn(0, encoded, **parameters), 0.5
    )
    fixed = compile_spec(SPEC, gauge_fix={"K": 1.0})
    if fixed.gauge_fix is None:
        msg = "Expected a declared gauge map"
        raise RuntimeError(msg)
    coordinates = fixed.gauge_fix.encode(physical, parameters)
    if not coordinates.valid:
        msg = "Positive input must admit the declared gauge map"
        raise RuntimeError(msg)
    np.testing.assert_allclose(coordinates.state, [0.5, 0.25])
    np.testing.assert_allclose(
        fixed.eval_fn(0, coordinates.state, **coordinates.parameters), derivative / 12
    )
    np.testing.assert_allclose(
        fixed.observables["fraction"].eval_fn(0, coordinates.state), 0.5
    )
    for name, compiled, coordinate_system in [
        ("natural", model, "natural"),
        ("log", model, "declared"),
        ("gauge-fixed", fixed, "natural"),
    ]:
        artifact = export_latex(compiled, coordinates=coordinate_system)
        (directory / f"{name}.tex").write_text(artifact.latex)
    graph = export_transition_diagram(normalize_rhs(SPEC))
    (directory / "transfer.dot").write_text(graph.dot)
    receipt = {
        "source_identity": StructuralModelIdentity.from_compiled(model).digest,
        "fixed_identity": StructuralModelIdentity.from_compiled(fixed).digest,
        "diagram_structure_digest": graph.structure_digest,
        "physical_state": physical.tolist(),
        "physical_derivative": derivative.tolist(),
        "log_derivative": [-0.5, 1.0],
        "fixed_state": coordinates.state.tolist(),
        "observed_fraction": 0.5,
        "scope": (
            "pointwise positive-domain control; no trajectory or identifiability claim"
        ),
    }
    (directory / "control.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
