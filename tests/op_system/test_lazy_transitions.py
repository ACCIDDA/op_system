"""Transitions with sums are expanded when the expanded form is read."""

from __future__ import annotations

import ast
import copy
import json
import pickle  # ruff: ignore[suspicious-pickle-import]
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_system import _ir_expand, compile_spec, normalize_rhs
from op_system._deferred import Deferred, TransitionRecord
from op_system._errors import InvalidRhsSpecError
from op_system.identity import structural_model_json

if TYPE_CHECKING:
    from collections.abc import Callable

FORCE = "beta * sum_over(C[age, age:b] * I[loc, age:b], age=b)"


def _spec(size: int = 3) -> dict[str, Any]:
    return {
        "kind": "transitions",
        "axes": [
            {"name": "loc", "coords": ["x", "y"]},
            {"name": "age", "coords": [f"a{i}" for i in range(size)]},
        ],
        "state": ["S[loc,age]", "I[loc,age]", "R[loc]", "W"],
        "aliases": {"foi[loc,age]": FORCE},
        "transitions": [
            {
                "name": "direct",
                "from": "S[loc,age]",
                "to": "I[loc,age]",
                "rate": FORCE,
            },
            {
                "name": "alias",
                "from": "S[loc,age]",
                "to": "I[loc,age]",
                "rate": "foi[loc,age]",
            },
            {"name": "leave", "from": "I[loc,age]", "to": "R[loc]", "rate": FORCE},
            {
                "name": "births",
                "from": None,
                "to": "S[loc,age=a0]",
                "rate": "mu * sum_over(I[loc, age:b], age=b)",
            },
            {
                "name": "pinned",
                "from": "R[loc=x]",
                "to": "W",
                "rate": "sum_over(I[loc:x, age:b], age=b)",
            },
            {"name": "plain", "from": "W", "to": "R[loc=y]", "rate": "mu"},
        ],
    }


def _stored(value: Any) -> Any:  # ruff: ignore[any-type]
    data = pickle.dumps(value)
    return pickle.loads(data)  # ruff: ignore[suspicious-pickle-usage]


@pytest.fixture
def terms(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the terms that the expansion of sums writes.

    Returns:
        A list with one entry for each written node.
    """
    written: list[int] = []
    original: Callable[..., Any] = _ir_expand._substitute_in_body  # ruff: ignore[private-member-access]

    def count(*args: object, **kwargs: object) -> object:
        written.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_ir_expand, "_substitute_in_body", count)
    return written


def test_compilation_does_not_expand_the_sums(terms: list[int]) -> None:
    """A sum in a rate has no cost for each cell before it is read."""
    spec = _spec(12)
    del spec["aliases"], spec["transitions"][1]
    compiled = compile_spec(spec)
    values = compiled.eval_fn(
        0.0, np.ones(len(compiled.state_names)), C=np.ones((12, 12)), beta=0.1, mu=0.2
    )

    assert np.isfinite(values).all()
    assert not terms
    assert len(compiled.meta["transitions"]) == 24 + 24 + 2 + 1 + 1
    assert not terms
    assert compiled.meta["transitions"][0]["rate"].count("I[loc, age:a") == 12
    assert terms


def test_aliases_are_inlined_into_the_cells_that_are_read(terms: list[int]) -> None:
    """Reading one equation does not build the others."""
    rhs = normalize_rhs(_spec(12))
    terms.clear()
    first = rhs.equations_ir[0]
    once = len(terms)

    assert first is rhs.equations_ir[0]
    assert len(terms) == once
    assert len(rhs.equations_ir) == 24 + 24 + 2 + 1
    tuple(rhs.equations_ir)
    assert len(terms) > 5 * once


def test_expanded_forms_keep_their_values() -> None:
    """The equations, the records and the reactions have the full text."""
    rhs = normalize_rhs(_spec(2))
    records = rhs.meta["transitions"]
    direct, alias, leave = records[0], records[4], records[8]
    total = direct["rate"]

    assert (direct["from"], direct["to"]) == ("S__loc_x__age_a0", "I__loc_x__age_a0")
    assert "sum_over" not in total
    assert total.count("I[loc, age:a") == 2
    assert leave["name"] == "leave"
    assert "I__loc_x__age_a0" in leave["rate"]
    assert "I__loc_x__age_a1" in leave["rate"]
    assert alias["rate"] == "foi__loc_x__age_a0"
    assert isinstance(rhs.equations[0], str)
    reaction = rhs.reactions_ir[0]  # type: ignore[union-attr]
    assert "sum_over" not in reaction.rate_string
    assert reaction.rate_ir_full is reaction.rate_ir_full


def test_normalized_results_can_be_copied_and_compared() -> None:
    """Values that are built later do not change equality or storage."""
    rhs, other = normalize_rhs(_spec()), normalize_rhs(_spec())
    stored = _stored(rhs)

    assert rhs == other
    assert stored == rhs
    assert copy.deepcopy(rhs) == rhs
    assert type(stored.meta["transitions"][0]) is dict
    first, second = compile_spec(_spec()), compile_spec(_spec())
    assert [dict(record) for record in first.meta["transitions"]]
    assert structural_model_json(first) == structural_model_json(second)


@pytest.mark.parametrize("name", [None, "unnamed"])
def test_an_invalid_sum_is_refused_at_compilation(name: str | None) -> None:
    """Later expansion does not delay the error."""
    spec = _spec()
    spec["transitions"][0] |= {"rate": "integrate_over(I[loc, age:b], age=b)"}
    if name is None:
        del spec["transitions"][0]["name"]

    with pytest.raises(InvalidRhsSpecError, match="age"):
        normalize_rhs(spec)


READERS: dict[str, Callable[[Any], Any]] = {
    "getitem": lambda r: {"from": "S", "rate": r["rate"]},
    "get": lambda r: {"from": "S", "rate": r.get("rate")},
    "items": lambda r: dict(list(r.items())),
    "values": lambda r: dict(zip(r, r.values(), strict=True)),
    "dict": dict,
    "unpack": lambda r: {**r},
    "copy": lambda r: r.copy(),
    "copy.copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": _stored,
    "json": lambda r: json.loads(json.dumps(r)),
    "json indent": lambda r: json.loads(json.dumps(r, indent=1)),
    "repr": lambda r: ast.literal_eval(repr(r)),
    "or": lambda r: r | {},
    "ror": lambda r: {} | r,
    "pop": lambda r: {"rate": r.pop("rate"), **r},
    "popitem": lambda r: dict([r.popitem(), *r.items()]),
    "setdefault": lambda r: {"from": "S", "rate": r.setdefault("rate", "no")},
    "identity": lambda r: r,
}


@pytest.mark.parametrize("read", READERS.values(), ids=READERS.keys())
def test_each_way_to_read_a_record_gives_the_text(read: Callable[[Any], Any]) -> None:
    """The stored placeholder is never visible."""
    record = TransitionRecord({"from": "S", "rate": "placeholder"}, lambda: "full")

    assert read(record) == {"from": "S", "rate": "full"}


def test_a_record_can_be_changed() -> None:
    """A written value is not replaced by the text later."""
    record = TransitionRecord({"from": "S", "rate": "placeholder"}, lambda: "full")
    same = TransitionRecord({"from": "S", "rate": "other"}, lambda: "full")

    assert record == same
    record["rate"] = "mine"
    record |= {"to": "I"}
    assert isinstance(record, TransitionRecord)
    assert record == {"from": "S", "rate": "mine", "to": "I"}
    assert record != same
    del record["rate"]
    assert record.get("rate") is None
    same.clear()
    assert same == {}


def test_a_deferred_value_is_built_once() -> None:
    """Later calls give the same object."""
    calls: list[int] = []

    def build(value: int) -> list[int]:
        calls.append(value)
        return [value]

    deferred = Deferred(build, 3)

    assert deferred() is deferred()
    assert calls == [3]
