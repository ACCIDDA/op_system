"""Enforce the reviewed public surface and execute its published workflows."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import json
import re
import runpy
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import op_system

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
INVENTORY = json.loads((ROOT / "scripts/api_inventory.json").read_text())
CORE = [row for row in INVENTORY["entries"] if row["scope"] != "provider"]


def _exports(module: ModuleType) -> list[str]:
    explicit = getattr(module, "__all__", None)
    if explicit is not None:
        return list(explicit)
    assert module.__file__ is not None
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and not node.name.startswith("_")
    ]
    for node in tree.body:
        targets = (
            [node.target]
            if isinstance(node, ast.AnnAssign)
            else node.targets
            if isinstance(node, ast.Assign)
            else []
        )
        names.extend(
            target.id
            for target in targets
            if isinstance(target, ast.Name) and not target.id.startswith("_")
        )
    return names


def test_public_surface_has_inventory() -> None:
    """A new public module/export cannot silently inherit another example map."""
    expected: set[str] = set()
    modules = ["op_system"] + [
        "op_system." + path.stem
        for path in Path(op_system.__file__).parent.glob("*.py")
        if not path.stem.startswith("_")
    ]
    for name in modules:
        module = importlib.import_module(name)
        expected.update(name + "." + export for export in _exports(module))
    documented = [row["import"] for row in CORE]
    assert len(documented) == len(set(documented))
    assert set(documented) == expected


@pytest.mark.parametrize("row", CORE, ids=itemgetter("import"))
def test_inventory_fields_methods_and_sources(row: dict[str, Any]) -> None:
    """Owned methods, record fields and real workflow paths remain explicit."""
    module_name, name = row["import"].rsplit(".", 1)
    obj = getattr(importlib.import_module(module_name), name)
    fields: list[str] = []
    methods = []
    if inspect.isclass(obj):
        fields = (
            [
                field.name
                for field in dataclasses.fields(obj)
                if not field.name.startswith("_")
            ]
            if dataclasses.is_dataclass(obj)
            else list(getattr(obj, "_fields", ()))
        )
        for owner in obj.__mro__:
            if not owner.__module__.startswith("op_system"):
                continue
            for method, value in vars(owner).items():
                if method.startswith("_") or method in methods:
                    continue
                callback = (
                    value.__func__
                    if isinstance(value, (staticmethod, classmethod))
                    else value
                )
                if inspect.isfunction(callback) or isinstance(value, property):
                    methods.append(method)
    assert fields == row["fields"]
    assert methods == row["owned_methods"]
    assert row["workflows"]
    assert all((ROOT / path).is_file() for path in row["workflows"])
    assert row["reference"].startswith("api-reference/")


def test_every_public_record_field_has_reference_description() -> None:
    """Rendered Attributes or explicit reference tables cover every record field."""
    import griffe  # ruff: ignore[import-outside-top-level] - docs dependency, optional lanes select other tests

    model = griffe.load(
        "op_system", search_paths=[str(Path(op_system.__file__).parent.parent)]
    )
    notes = "\n".join(
        path.read_text() for path in (ROOT / "scripts/api_reference_notes").glob("*.md")
    )
    checked = set()
    for row in CORE:
        if not row["fields"] or row["import"] in checked:
            continue
        checked.add(row["import"])
        path = row["import"].split(".")[1:]
        member: Any = model
        for part in path:
            member = member.members[part]
            if member.is_alias:
                member = member.final_target
        attributes: set[str] = set()
        if member.docstring:
            for section in member.docstring.parse("google"):
                if section.kind.value == "attributes":
                    attributes.update(value.name for value in section.value)
        if f"### {path[-1]}\n" in notes:
            section = notes.split(f"### {path[-1]}\n", 1)[1].split("\n### ", 1)[0]
            fields = re.findall(r"^\| `([^`]+)` \|", section, re.MULTILINE)
            assert fields == row["fields"], row["import"]
        else:
            assert set(row["fields"]) <= attributes, row["import"]


CORE_GUIDES = [
    "aging-chains",
    "dependency-structure",
    "getting-started",
    "impulses",
    "latent-observables",
    "latex-export",
    "numerical-qualification",
    "parameter-declarations",
    "portable-ir",
    "reaction-balances",
    "renewal-births",
    "state-representations",
    "structural-identity",
    "time-indexed-parameters",
    "transition-diagrams",
]


@pytest.mark.parametrize("guide", CORE_GUIDES)
def test_complete_core_guide_source(
    guide: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Run every Python block in each complete core authoring workflow."""
    source = (ROOT / f"docs/guides/{guide}.md").read_text()
    if guide == "transition-diagrams":
        monkeypatch.chdir(tmp_path)
    namespace: dict[str, Any] = {}
    blocks = re.findall(r"```python\n(.*?)\n```", source, re.DOTALL)
    assert blocks
    for block in blocks:
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted repository guide


def test_jax_batching_guide_source() -> None:
    """The required JAX lane executes the actual JIT/vmap guide against values."""
    pytest.importorskip("jax")
    source = (ROOT / "docs/guides/batched-models.md").read_text()
    namespace: dict[str, Any] = {}
    for block in re.findall(r"```python\n(.*?)\n```", source, re.DOTALL):
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted repository guide
    np.testing.assert_allclose(namespace["derivatives"], [-0.1, -0.3, -0.6], rtol=1e-6)


def test_numba_guide_source() -> None:
    """The required optional-Numba lane executes its actual public example."""
    pytest.importorskip("numba")
    source = (ROOT / "docs/guides/numba.md").read_text()
    namespace: dict[str, Any] = {}
    for block in re.findall(r"```python\n(.*?)\n```", source, re.DOTALL):
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted repository guide


def test_engine_coordinate_guide_source() -> None:
    """The pinned consumer lane runs both actual coordinate/engine guide blocks."""
    pytest.importorskip("op_engine")
    source = (ROOT / "docs/guides/log-state-coordinates.md").read_text()
    namespace: dict[str, Any] = {}
    for block in re.findall(r"```python\n(.*?)\n```", source, re.DOTALL):
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted repository guide


def test_compile_reference_vocabulary() -> None:
    """Execute the diagnostic supplement without modifying shared typing objects."""
    source = (ROOT / "scripts/api_reference_notes/compile.md").read_text()
    namespace: dict[str, Any] = {}
    for block in re.findall(r"```python\n(.*?)\n```", source, re.DOTALL):
        exec(block, namespace)  # ruff: ignore[exec-builtin] - trusted reference
    assert len(namespace["messages"]) == 8


def test_public_api_companion() -> None:
    """Execute the public method/typing companion's independent controls."""
    runpy.run_path(str(ROOT / "examples/public_api.py"), run_name="__main__")


def test_uncovered_public_export_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """An added export without a reviewed example entry fails the inventory gate."""
    monkeypatch.setattr(op_system, "__all__", [*op_system.__all__, "uncovered_api"])
    with pytest.raises(AssertionError):
        test_public_surface_has_inventory()


def test_rendered_reference_negative_controls(tmp_path: Path) -> None:
    """Missing anchors, stale table content and private members fail separately."""
    root = tmp_path / "source"
    site = tmp_path / "site"
    scripts = root / "scripts"
    notes = scripts / "api_reference_notes"
    notes.mkdir(parents=True)
    provider = root / "flepimop2-op_system/tests"
    provider.mkdir(parents=True)
    (provider / "api_inventory.json").write_text("[]")
    (scripts / "api_inventory.json").write_text(
        json.dumps({
            "entries": [
                {
                    "import": "op_system.Sample",
                    "scope": "core",
                    "owned_methods": ["inspect"],
                    "reference": "api-reference/sample/index.html#op_system.Sample",
                }
            ]
        })
    )
    (notes / "sample.md").write_text(
        "\n### Sample\n\n| Field | Meaning |\n| --- | --- |\n"
        "| `value` | Current contract. |\n"
    )
    page = site / "api-reference/sample/index.html"
    page.parent.mkdir(parents=True)
    content = (
        '<h2 id="op_system.Sample">Sample</h2><h3 id="sample">Sample</h3>'
        "<table><tr><td><code>value</code></td><td>Current contract.</td></tr></table>"
        '<h3 id="op_system.Sample.inspect">Inspect</h3>'
    )
    check = runpy.run_path(str(ROOT / "scripts/check_api_reference.py"))["check"]
    page.write_text(content)
    assert check(root, site) == []
    for mutated, expected in [
        (content.replace('id="op_system.Sample"', ""), "Missing reference:"),
        (
            content.replace('id="op_system.Sample.inspect"', ""),
            "Missing method reference:",
        ),
        (
            content.replace("Current contract.", "Superseded contract."),
            "Stale record table:",
        ),
        (content + '<h3 id="op_system._Private">Private</h3>', "Private reference:"),
    ]:
        page.write_text(mutated)
        assert any(error.startswith(expected) for error in check(root, site))
