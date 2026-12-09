"""Independent expected compartment graphs and Graphviz parsing checks."""

from __future__ import annotations

import json
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] -- independent DOT parser
from dataclasses import replace

import pytest

from op_system import export_transition_diagram, normalize_rhs
from op_system._errors import InvalidRhsSpecError, UnsupportedFeatureError


def test_sir_and_external_input_preserve_every_edge() -> None:
    """Unnamed/source-only transitions cannot disappear with reaction filtering."""
    rhs = normalize_rhs({
        "kind": "transitions",
        "state": ["S", "I", "R"],
        "transitions": [
            {"from": "S", "to": "I", "rate": "beta*I", "name": "infection"},
            {"from": "I", "to": "R", "rate": "gamma"},
            {"from": None, "to": "S", "rate": "imports"},
        ],
    })
    graph = export_transition_diagram(rhs)
    assert graph.states == ("S", "I", "R")
    assert [(e.source, e.target, e.name, e.rate_kind) for e in graph.transitions] == [
        ("S", "I", "infection", "per_capita_hazard"),
        ("I", "R", None, "per_capita_hazard"),
        (None, "S", None, "absolute_flux"),
    ]
    assert "beta" in graph.transitions[0].rate
    assert "I" in graph.transitions[0].rate
    assert graph == export_transition_diagram(rhs)
    assert "absolute flux" in graph.dot


def test_chain_is_linear_and_axis_cells_remain_distinct() -> None:
    """Generated chain stages produce their expected ordered physical flows."""
    rhs = normalize_rhs({
        "kind": "transitions",
        "state": ["S", "R"],
        "transitions": [],
        "chain": [
            {
                "name": "I",
                "length": 3,
                "entry": {"from": "S", "rate": "beta"},
                "forward": ["gamma", "gamma"],
                "exit": {"to": "R", "rate": "gamma"},
            }
        ],
    })
    graph = export_transition_diagram(rhs)
    assert {(e.source, e.target) for e in graph.transitions} == {
        ("S", "I1"),
        ("I1", "I2"),
        ("I2", "I3"),
        ("I3", "R"),
    }
    expanded = normalize_rhs({
        "kind": "transitions",
        "state": ["S[age]", "I[age]"],
        "axes": [{"name": "age", "type": "categorical", "coords": ["young", "old"]}],
        "transitions": [{"from": "S[age]", "to": "I[age]", "rate": "beta"}],
    })
    cells = export_transition_diagram(expanded)
    assert len(cells.states) == 4
    assert len(cells.transitions) == 2
    for edge in cells.transitions:
        assert edge.source is not None
        assert edge.source.removeprefix("S") == edge.target.removeprefix("I")


def test_graphviz_literal_labels_and_no_injected_nodes() -> None:
    """An independent Graphviz parser preserves escaped arbitrary label text."""
    dot = shutil.which("dot")
    if dot is None:
        pytest.skip("optional Graphviz renderer is not installed")
    rhs = normalize_rhs({
        "kind": "transitions",
        "state": ["S", "I"],
        "transitions": [{"from": "S", "to": "I", "rate": "beta"}],
    })
    attack = 'quote" ]; injected -> stolen [label="line\\next\n<&>'
    rhs = replace(
        rhs,
        meta={
            **rhs.meta,
            "transitions": [{"from": "S", "to": "I", "rate": "beta", "name": attack}],
        },
    )
    graph = export_transition_diagram(rhs)
    parsed = json.loads(
        subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] -- fixed executable/args, literal stdin
            [dot, "-Tjson"],
            input=graph.dot,
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        ).stdout
    )
    assert [node["name"] for node in parsed["objects"]] == ["n0", "n1"]
    assert len(parsed["edges"]) == 1
    assert parsed["edges"][0]["tail"] == 0
    assert parsed["edges"][0]["head"] == 1


def test_unsupported_dynamics_and_bounds_are_refused() -> None:
    """A complete graph is refused when declared dynamics cannot be represented."""
    expr = normalize_rhs({
        "kind": "expr",
        "state": ["X"],
        "equations": {"X": "-gamma*X"},
    })
    with pytest.raises(UnsupportedFeatureError, match="transitions specification"):
        export_transition_diagram(expr)
    rhs = normalize_rhs({
        "kind": "transitions",
        "state": ["S", "I"],
        "transitions": [{"from": "S", "to": "I", "rate": "beta"}],
    })
    with pytest.raises(ValueError, match="size limit"):
        export_transition_diagram(rhs, max_states=1)
    for block in (
        "operators",
        "sources",
        "couplings",
        "constraints",
        "op_system_impulses_ir",
        "op_system_may_have_history",
    ):
        with pytest.raises(UnsupportedFeatureError, match="additional"):
            export_transition_diagram(
                replace(rhs, meta={**rhs.meta, block: ["declared"]})
            )
    with pytest.raises(InvalidRhsSpecError, match="invalid endpoint"):
        export_transition_diagram(
            replace(
                rhs,
                meta={
                    **rhs.meta,
                    "transitions": [{"from": "S", "to": "unknown", "rate": "beta"}],
                },
            )
        )


def test_compact_axis_shifts_and_routing_refused_explicitly() -> None:
    """Valid compact compiler forms are unsupported, not corrupted metadata."""
    axis = {"name": "age", "type": "ordinal", "coords": ["young", "old"]}
    shift = normalize_rhs({
        "kind": "transitions",
        "state": ["S[age]"],
        "axes": [axis],
        "transitions": [
            {
                "coord_shift": {"axis": "age", "boundary": "stay"},
                "apply_to": ["S"],
                "rate": "g",
            }
        ],
    })
    routing = normalize_rhs({
        "kind": "transitions",
        "state": ["S[age]"],
        "axes": [axis],
        "transitions": [
            {"from": "S[age:i]", "to": "S[age:j]", "rate": "G[age:i,age:j]"}
        ],
    })
    for rhs in (shift, routing):
        with pytest.raises(UnsupportedFeatureError, match="Compact routing"):
            export_transition_diagram(rhs)
