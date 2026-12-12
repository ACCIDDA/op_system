"""Execute the published quickstart and independent-reaction example."""

from __future__ import annotations

import re
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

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
