"""Unread specification keys are reported instead of silently changing a model."""

from __future__ import annotations

import copy
import json
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_system import (
    UnknownSpecKeyWarning,
    compile_spec,
    normalize_rhs,
    validate_spec,
)
from op_system._spec_keys import find_unknown_keys
from op_system.validate import main

if TYPE_CHECKING:
    from pathlib import Path

EXPR: dict[str, Any] = {
    "kind": "expr",
    "axes": [
        {
            "name": "x",
            "type": "continuous",
            "domain": {"lb": 1.0, "ub": 100.0},
            "size": 5,
            "spacing": "geom",
        }
    ],
    "state": ["u[x]", "V"],
    "equations": {"u[x]": "-decay * u[x]", "V": "0"},
    "kernels": [
        {
            "name": "K",
            "axes": ["x"],
            "form": "gaussian",
            "params": {"scale": 1.0, "sigma": 0.5},
        }
    ],
    "operators": [
        {
            "name": "drift",
            "axis": "x",
            "kind": "advection",
            "velocity": "v",
        }
    ],
}
TRANSITIONS: dict[str, Any] = {
    "kind": "transitions",
    "state": ["S", "R"],
    "chain": [
        {
            "name": "I",
            "length": 2,
            "entry": {"from": "S", "rate": "beta"},
            "forward": ["g"],
            "exit": {"to": "R", "rate": "g"},
        }
    ],
    "transitions": [{"from": "R", "to": "S", "rate": "w", "name": "wane"}],
}


def _unknown(spec: dict[str, Any]) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        normalize_rhs(spec)
    return [str(w.message) for w in caught if w.category is UnknownSpecKeyWarning]


@pytest.mark.parametrize("spec", [EXPR, TRANSITIONS])
def test_valid_specifications_give_no_warning(spec: dict[str, Any]) -> None:
    """Every key in the two reference specifications is read."""
    assert _unknown(copy.deepcopy(spec)) == []


@pytest.mark.parametrize(
    ("base", "path", "where", "suggestion"),
    [
        (EXPR, (), "specification", "impulses"),
        (EXPR, ("axes", 0), "axes[0]", "spacing"),
        (EXPR, ("axes", 0, "domain"), "axes[0].domain", "lb"),
        (EXPR, ("kernels", 0), "kernels[0]", "params"),
        (EXPR, ("operators", 0), "operators[0]", "velocity"),
        (TRANSITIONS, (), "specification", "aliases"),
        (TRANSITIONS, ("transitions", 0), "transitions[0]", "reactants"),
        (TRANSITIONS, ("chain", 0), "chain[0]", "catalysts"),
        (TRANSITIONS, ("chain", 0, "entry"), "chain[0].entry", "rate"),
        (TRANSITIONS, ("chain", 0, "exit"), "chain[0].exit", "rate"),
    ],
)
def test_misspelled_key_names_its_location_and_a_close_key(
    base: dict[str, Any], path: tuple[str | int, ...], where: str, suggestion: str
) -> None:
    """One message identifies the block, the key and the likely intent."""
    spec = copy.deepcopy(base)
    target: Any = spec
    for step in path:
        target = target[step]
    typo = suggestion + "x"
    target[typo] = None
    assert _unknown(spec) == [
        (
            f"{where} has unknown key {typo!r}, which op_system does not recognize; "
            f"did you mean {suggestion!r}?"
        )
    ]


def test_lost_impulse_and_changed_grid_are_reported() -> None:
    """The two motivating misspellings no longer pass without a message."""
    spec = copy.deepcopy(EXPR)
    spec["axes"][0]["spacng"] = spec["axes"][0].pop("spacing")
    spec["impulse"] = [
        {"time": 5.0, "updates": [{"target": "V", "operation": "add", "expr": "1"}]}
    ]
    with pytest.warns(UnknownSpecKeyWarning) as caught:
        compiled = compile_spec(spec)
    assert len(caught) == 2
    assert all(w.filename == __file__ for w in caught)
    assert not compiled.impulses


def test_block_of_the_other_kind_is_reported() -> None:
    """Equations have no effect in a transition specification."""
    spec = copy.deepcopy(TRANSITIONS)
    spec["equations"] = {"S": "0"}
    assert _unknown(spec) == [
        (
            "specification key 'equations' is ignored because it requires kind "
            "'expr', not 'transitions'"
        )
    ]


def test_reserved_and_private_keys_are_accepted() -> None:
    """Documented reserved blocks and generated transition keys stay quiet."""
    spec = copy.deepcopy(TRANSITIONS)
    spec.update(sources=[], couplings=[], constraints=[])
    spec["transitions"][0]["_op_system_origin"] = "transitions[0]"
    assert find_unknown_keys(spec) == []


def test_meta_blocks_are_checked_only_when_they_are_used() -> None:
    """Operators may live under ``meta``; other metadata is free-form."""
    spec = copy.deepcopy(EXPR)
    operators = spec.pop("operators")
    operators[0]["directon"] = "both"
    spec["meta"] = {"author_note": "free", "operators": operators}
    (message,) = find_unknown_keys(spec)
    assert message.startswith("meta.operators[0] has unknown key 'directon'")


@pytest.mark.parametrize(
    "spec", [None, [], {"kind": "pde", "x": 1}, {"axes": [3], "chain": "no"}]
)
def test_malformed_specifications_are_left_to_normalization(spec: object) -> None:
    """The key check never fails on a specification that normalization rejects."""
    assert find_unknown_keys(spec) == []


@pytest.mark.parametrize("key", ["time_varying", "sparse_routing"])
def test_keys_with_their_own_error_are_not_reported_twice(key: str) -> None:
    """Normalization already explains these keys; the warning must not hide that."""
    spec = {**copy.deepcopy(EXPR), key: {}}
    assert find_unknown_keys(spec) == []
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnknownSpecKeyWarning)
        with pytest.raises((ValueError, NotImplementedError), match=r"time|sparse"):
            normalize_rhs(spec)


def test_older_chain_exit_spelling_is_accepted() -> None:
    """``to`` on a chain sets the same destination as ``exit.to``."""
    spec = copy.deepcopy(TRANSITIONS)
    spec["chain"][0]["to"] = spec["chain"][0].pop("exit")["to"]
    assert _unknown(spec) == []
    assert normalize_rhs(spec).equations == normalize_rhs(TRANSITIONS).equations


def test_state_axes_requires_an_expression_model() -> None:
    """Transition models do not read ``state_axes``."""
    spec = {**copy.deepcopy(TRANSITIONS), "state_axes": {"S": []}}
    (message,) = _unknown(spec)
    assert "'state_axes'" in message
    assert "requires kind 'expr'" in message


@pytest.mark.parametrize("block", ["axes", "transitions"])
def test_array_blocks_keep_their_normalization_error(block: str) -> None:
    """A malformed array block gives the usual error from normalization."""
    spec = {**copy.deepcopy(TRANSITIONS), block: np.arange(3)}
    with pytest.raises(ValueError, match=f"{block} must be a list"):
        normalize_rhs(spec)


def test_validation_reports_an_array_axes_block() -> None:
    """The key check does not make validation raise."""
    spec = {**copy.deepcopy(TRANSITIONS), "axes": np.arange(3)}
    assert not validate_spec(spec).ok


def test_validation_reports_warnings_without_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reports and the command line show unread keys; the spec still passes."""
    spec = {**copy.deepcopy(TRANSITIONS), "alias": {"q": "1"}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = validate_spec(spec)
    assert report.ok
    (message,) = report.warnings
    assert "'alias'" in message

    failing = validate_spec({"kind": "expr", "state": ["S"], "equation": {}})
    assert not failing.ok
    assert "did you mean 'equations'?" in failing.warnings[0]

    path = tmp_path / "model.yml"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert main([str(path)]) == 0
    assert f"warning: {message}" in capsys.readouterr().out
    assert main([str(path), "--json"]) == 0
    (entry,) = json.loads(capsys.readouterr().out).values()
    assert entry["warnings"] == [message]


@pytest.mark.parametrize(
    "size", [5.7, float("nan"), float("inf"), "5", True, -(10**400)]
)
def test_axis_size_must_be_integral(size: object) -> None:
    """A fractional grid size is an error rather than being truncated."""
    spec = copy.deepcopy(EXPR)
    spec["axes"][0]["size"] = size
    with pytest.raises(ValueError, match=r"size must be (an integer )?>= 2"):
        normalize_rhs(spec)
    spec["axes"][0]["size"] = 5.0
    assert normalize_rhs(spec).meta["axes"][0]["size"] == 5


def test_chain_length_must_be_integral() -> None:
    """A fractional chain length is an error rather than being truncated."""
    spec = copy.deepcopy(TRANSITIONS)
    spec["chain"][0]["length"] = 2.5
    with pytest.raises(ValueError, match="length must be an integer >= 2"):
        normalize_rhs(spec)
