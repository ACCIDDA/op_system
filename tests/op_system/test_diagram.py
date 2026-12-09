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
        assert edge.target is not None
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


def test_compact_axis_shifts_and_routing_expand_explicitly() -> None:
    """Compact declarations retain every routed pair and real shift flow."""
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
    assert len(export_transition_diagram(shift).transitions) == 1
    assert len(export_transition_diagram(routing).transitions) == 4


@pytest.mark.parametrize("boundary", ["stay", "absorb"])
@pytest.mark.parametrize("step", [-2, -1, 1, 2])
def test_shift_edges_match_compiled_rhs(boundary: str, step: int) -> None:
    """Graph-implied signed flows equal actual compiler flows at each boundary."""
    import numpy as np  # ruff: ignore[import-outside-top-level]

    from op_system import compile_spec  # ruff: ignore[import-outside-top-level]

    spec: dict[str, object] = {
        "kind": "transitions",
        "state": ["S[age]"],
        "axes": [{"name": "age", "type": "ordinal", "coords": ["a", "b", "c"]}],
        "transitions": [
            {
                "coord_shift": {"axis": "age", "boundary": boundary, "step": step},
                "apply_to": ["S"],
                "rate": "g",
            }
        ],
    }
    rhs = normalize_rhs(spec)
    graph = export_transition_diagram(rhs)
    values = np.array([2.0, 3.0, 5.0])
    expected = np.zeros_like(values)
    for index, state in enumerate(graph.states):
        edges = [edge for edge in graph.transitions if edge.source == state]
        target_index = index + step
        assert len(edges) == (1 if boundary == "absorb" or 0 <= target_index < 3 else 0)
        for edge in edges:
            expected[index] -= 0.4 * values[index]
            if edge.target is not None:
                assert graph.states.index(edge.target) == target_index
                expected[target_index] += 0.4 * values[index]
            else:
                assert boundary == "absorb"
                assert "external_loss" in graph.dot
    compiled = compile_spec(spec)
    assert compiled.pytree_eval_fn is not None
    actual = compiled.pytree_eval_fn(0.0, {"S": values}, g=np.array(0.4))["S"]
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_matrix_routing_named_pairs_pins_and_expansion_bound() -> None:
    """Cross-slab pairs preserve names and the symbolic source/target indices."""
    rhs = normalize_rhs({
        "kind": "transitions",
        "state": ["S[age,vax]"],
        "axes": [
            {"name": "age", "type": "ordinal", "coords": ["a", "b"]},
            {"name": "vax", "coords": ["u", "v"]},
        ],
        "transitions": [
            {
                "from": "S[age:i,vax=u]",
                "to": "S[age:j,vax=v]",
                "rate": "G[age:i,age:j]*r[vax]",
                "name": "vaccinate",
            }
        ],
    })
    graph = export_transition_diagram(rhs, max_transitions=4)
    assert len(graph.transitions) == 4
    assert all(
        edge.name == "vaccinate"
        and edge.source is not None
        and edge.source.endswith("vax_u")
        and edge.target is not None
        and edge.target.endswith("vax_v")
        and "vax:u" in edge.rate
        for edge in graph.transitions
    )
    with pytest.raises(ValueError, match="expanded size"):
        export_transition_diagram(rhs, max_transitions=3)


def test_target_only_routing_preserves_fanout_and_shared_axes() -> None:
    """Each scalar source fans out once per routed target, within its own slab."""
    rhs = normalize_rhs({
        "kind": "transitions",
        "state": ["I[loc]", "S[loc,age]"],
        "axes": [
            {"name": "age", "type": "ordinal", "coords": ["a", "b"]},
            {"name": "loc", "coords": ["x", "y"]},
        ],
        "transitions": [
            {"from": "I[loc]", "to": "S[loc,age:j]", "rate": "w[age:j]*r[loc]"}
        ],
    })
    graph = export_transition_diagram(rhs)
    assert len(graph.transitions) == 4
    assert [edge.rate for edge in graph.transitions] == [
        "w[age:a] * r[loc:x]",
        "w[age:b] * r[loc:x]",
        "w[age:a] * r[loc:y]",
        "w[age:b] * r[loc:y]",
    ]


def test_bare_routed_axis_rates_are_refused() -> None:
    """A valid compiler declaration need not define one conservative edge hazard."""
    rhs = normalize_rhs({
        "kind": "transitions",
        "state": ["S[age]"],
        "axes": [{"name": "age", "type": "ordinal", "coords": ["a", "b"]}],
        "transitions": [
            {"from": "S[age:i]", "to": "S[age:j]", "rate": "G[age:i,age:j]*r[age]"}
        ],
    })
    with pytest.raises(UnsupportedFeatureError, match="Bare routed-axis"):
        export_transition_diagram(rhs)
