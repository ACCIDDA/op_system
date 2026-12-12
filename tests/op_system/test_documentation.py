"""Execute the published quickstart and independent-reaction example."""

from __future__ import annotations

import re
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml  # type: ignore[import-untyped]

import op_system
from op_system import latex

ROOT = Path(__file__).resolve().parents[2]


def test_root_reference_constants_and_aliases_execute() -> None:
    """The actual reference supplement exercises constants and shared aliases."""
    notes = (ROOT / "scripts/api_reference_notes/op-system.md").read_text()
    documented = re.findall(r'<span id="op_system\.([^\"]+)"></span>', notes)
    expected = {
        name
        for name in op_system.__all__
        if name.isupper() or name in {"__version__", "NormalizedRhs", "StateDict"}
    }
    assert set(documented) == expected
    assert len(documented) == len(expected)
    namespace: dict[str, Any] = {}
    for block in re.findall(r"```python\n(.*?)\n```", notes, re.DOTALL):
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted reference
    assert "derivative" in namespace


def test_root_reference_generator_keeps_supplement(tmp_path: Path) -> None:
    """Regeneration retains the checked constant and alias reference text."""
    generator = runpy.run_path(str(ROOT / "scripts/api-reference.py"))
    generator["generate_api_index_doc"](tmp_path)
    page = (tmp_path / "op-system.md").read_text()
    notes = (ROOT / "scripts/api_reference_notes/op-system.md").read_text()
    assert "## ::: op_system" in page
    assert notes in page


@pytest.mark.parametrize(
    ("module_name", "record_name"),
    [
        ("observables", "ObservableReduction"),
        ("observables", "ObservableDefinition"),
        ("observables", "CompiledObservable"),
        ("impulses", "ImpulseUpdate"),
        ("impulses", "CompiledImpulse"),
    ],
)
def test_observable_and_map_reference_fields(
    module_name: str, record_name: str
) -> None:
    """Missing, stale or reordered record-field rows fail the reference check."""
    notes = (ROOT / f"scripts/api_reference_notes/{module_name}.md").read_text()
    section = notes.split(f"### {record_name}\n", 1)[1].split("\n### ", 1)[0]
    documented = re.findall(r"^\| `([^`]+)` \|", section, re.MULTILINE)
    assert documented == list(getattr(op_system, record_name)._fields)


def test_observable_guide_against_independent_values() -> None:
    """The actual guide separates RHS and instantaneous observable requirements."""
    notes = (ROOT / "docs/guides/latent-observables.md").read_text()
    namespace: dict[str, Any] = {}
    for block in re.findall(r"```python\n(.*?)\n```", notes, re.DOTALL):
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted guide
    np.testing.assert_allclose(namespace["rhs_value"], [-1.0])
    np.testing.assert_allclose(namespace["observed"], 11.0)
    np.testing.assert_array_equal(namespace["y"], [2.0])
    observable = namespace["observable"]
    assert observable.definition.units == "declared-output"
    assert observable.state_dependencies == ("x",)
    assert observable.time_dependent
    assert "gain" not in namespace["compiled"].param_names


def test_observable_guide_measures_against_independent_totals() -> None:
    """The guide's actual YAML distinguishes physical integration from summing."""
    notes = (ROOT / "docs/guides/latent-observables.md").read_text()
    block = re.findall(r"```yaml\n(.*?)\n```", notes, re.DOTALL)[0]
    compiled = op_system.compile_spec(yaml.safe_load(block))
    state = {
        "rho": np.asarray([1.1, 1.5, 2.4]),
        "mass": np.asarray([0.11, 0.45, 1.44]),
        "counter": np.asarray(7.0),
    }
    expected: dict[str, float | list[float]] = {
        "physical_total": 4.0,
        "extensive_total": 2.0,
        "counter_value": 7.0,
        "center_sample": 1.5,
        "field": [2.2, 3.0, 4.8],
    }
    for name, value in expected.items():
        observed = compiled.observables[name].pytree_eval_fn(0.0, state, gain=2.0)
        np.testing.assert_allclose(np.asarray(observed), value)
    definition = compiled.observables["physical_total"].definition
    assert definition.reduction == op_system.ObservableReduction("integral", ("x",))
    assert definition.units == "items"
    assert compiled.observables["field"].output_shape == (3,)
    assert compiled.observables["field"].coordinates == (
        ("x", ("0.05", "0.25", "0.7")),
    )


def test_recorded_map_guide_against_independent_values() -> None:
    """The published map updates only its selected cell without mutating input."""
    notes = (ROOT / "docs/guides/impulses.md").read_text()
    namespace: dict[str, Any] = {}
    for block in re.findall(r"```python\n(.*?)\n```", notes, re.DOTALL):
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted guide
    np.testing.assert_array_equal(namespace["post"], [7.0, 3.0])
    np.testing.assert_array_equal(namespace["state"], [2.0, 3.0])
    assert namespace["event"].parameter_shapes == (("amount", (2,)),)
    assert "amount" not in namespace["model"].param_names


def test_dependency_guide_keeps_pinned_and_global_reads() -> None:
    """The complete published workflow retains nonlocal state and output reads."""
    blocks = re.findall(
        r"```python\n(.*?)\n```",
        (ROOT / "docs/guides/dependency-structure.md").read_text(),
        re.DOTALL,
    )
    namespace: dict[str, Any] = {}
    for block in blocks:
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted guide
    assert namespace["record"]["state"]["rows"] == [[0], [0, 1], [0, 2]]
    assert namespace["record"]["observable_state"]["rows"] == [[0, 1, 2]]


def test_readme_quickstart_matches_sir_equations() -> None:
    """The README's actual Python block has an independently computed RHS."""
    blocks = re.findall(
        r"```python\n(.*?)\n```", (ROOT / "README.md").read_text(), re.DOTALL
    )
    namespace: dict[str, Any] = {}
    exec(blocks[0], namespace)  # ruff: ignore[exec-builtin] - trusted repository documentation
    np.testing.assert_allclose(namespace["dydt"], [-0.2997, 0.1997, 0.1])


def test_independent_reaction_example_checks_named_axes_and_forcing() -> None:
    """The standalone example runs and retains explicit independent coordinates."""
    namespace = runpy.run_path(str(ROOT / "examples/independent_reactions.py"))
    result = namespace["run_example"]()
    assert result["forcing_breakpoints"] == (1.0,)
    assert result["independent_axes"] == ("rep",)
    assert result["population"] == [10.0, 20.0]


def test_readme_history_provider_example_is_executable() -> None:
    """The actual history-hook workflow returns the provider's zero signal."""
    blocks = re.findall(
        r"```python\n(.*?)\n```", (ROOT / "README.md").read_text(), re.DOTALL
    )
    namespace: dict[str, Any] = {}
    exec(blocks[-1], namespace)  # ruff: ignore[exec-builtin] - trusted repository documentation
    np.testing.assert_array_equal(namespace["out"]["x"], [0.0, 0.0])


@pytest.mark.parametrize("record_name", ["LatexEquation", "LatexSymbol", "LatexExport"])
def test_latex_reference_covers_record_fields(record_name: str) -> None:
    """A new record field must have an entry in the rendered reference notes."""
    notes = (ROOT / "scripts/api_reference_notes/latex.md").read_text()
    section = notes.split(f"### {record_name}\n", 1)[1].split("\n### ", 1)[0]
    documented = re.findall(r"^\| `([^`]+)` \|", section, re.MULTILINE)
    assert documented == list(getattr(latex, record_name)._fields)


def test_latex_guide_executes_actual_natural_and_declared_views() -> None:
    """The published blocks retain annotations and explicit coordinate scope."""
    blocks = re.findall(
        r"```python\n(.*?)\n```",
        (ROOT / "docs/guides/latex-export.md").read_text(),
        re.DOTALL,
    )
    namespace: dict[str, Any] = {}
    for block in blocks:
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted guide
    assert namespace["artifact"].model == namespace["transformed"].model
    assert (
        namespace["artifact"].coordinate_system
        != namespace["transformed"].coordinate_system
    )
