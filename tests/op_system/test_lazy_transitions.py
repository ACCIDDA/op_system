"""Transitions with sums are expanded when the expanded form is read."""

from __future__ import annotations

import copy
import dataclasses
import pickle  # ruff: ignore[suspicious-pickle-import]
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_system import _ir_expand, compile_spec, normalize_rhs
from op_system._deferred import Deferred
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


def test_compilation_does_not_expand_each_cell(terms: list[int]) -> None:
    """The work grows with the number of coordinates, not with its square."""
    counts = []
    for size in (12, 24):
        spec = _spec(size)
        spec["transitions"] = [spec["transitions"][i] for i in (0, 1, 3, 5)]
        terms.clear()
        compiled = compile_spec(spec)
        values = compiled.eval_fn(
            0.0,
            np.ones(len(compiled.state_names)),
            C=np.ones((size, size)),
            beta=0.1,
            mu=0.2,
        )
        assert np.isfinite(values).all()
        counts.append(len(terms))

    assert counts[1] < 2.5 * counts[0]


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
    """Records keep a sum compact. Equations and reactions have the full text."""
    rhs = normalize_rhs(_spec(2))
    records = rhs.meta["transitions"]
    direct, alias, leave = records[0], records[4], records[8]
    total = direct["rate"]

    assert (direct["from"], direct["to"]) == ("S__loc_x__age_a0", "I__loc_x__age_a0")
    assert total == "beta * sum_over(C[age, age:b] * I[loc, age:b], age=b)"
    assert leave["name"] == "leave"
    assert leave["rate"] == total
    assert leave["from"] == "I__loc_x__age_a0"
    assert "sum_over" not in rhs.equations[0]
    assert "I[loc, age:a1]" in rhs.equations[0]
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
    assert dataclasses.asdict(rhs)["state_names"] == rhs.state_names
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


def test_a_deferred_value_is_built_once() -> None:
    """Later calls give the same object."""
    calls: list[int] = []

    def build(value: int) -> list[int]:
        calls.append(value)
        return [value]

    deferred = Deferred(build, 3)

    assert deferred() is deferred()
    assert calls == [3]


@pytest.mark.parametrize(
    "transition",
    [
        {
            "from": "X[a:i, b]",
            "to": "X[a:j, b]",
            "rate": "sum_over(G[b, b:k] * p[b:k], b=k) * Q[a:i, a:j]",
        },
        {
            "apply_to": ["X"],
            "coord_shift": {"axis": "a", "boundary": "stay"},
            "rate": "sum_over(G[b, b:k] * p[b:k], b=k)",
        },
        {
            "from": "X[a=a1, b]",
            "to": "Y[b]",
            "rate": "sum_over(G[b, b:k] * X[a:a0, b:k], b=k)",
        },
    ],
    ids=["routing", "shift", "pinned"],
)
def test_full_forms_are_the_expanded_sums(transition: dict[str, Any]) -> None:
    """Later expansion uses the signs, masks and axes of the compact form."""
    axes = [
        {"name": "a", "coords": ["a0", "a1", "a2"]},
        {"name": "b", "coords": ["b0", "b1"]},
    ]
    rhs = normalize_rhs({
        "kind": "transitions",
        "axes": axes,
        "state": ["X[a, b]", "Y[b]"],
        "transitions": [transition | {"name": "move"}],
    })
    lookup = {str(axis["name"]): list(axis["coords"]) for axis in axes}

    def expanded(expression: Any) -> Any:  # ruff: ignore[any-type]
        return _ir_expand.expand_reduce_pointwise(
            expression,
            axes=rhs.meta["axes"],
            shaped_params=dict(rhs.shaped_params),
            open_axes=lookup,
            axis_coords=lookup,
        )

    assert rhs.equations_ir_reduce
    for full, compact in zip(rhs.equations_ir, rhs.equations_ir_reduce, strict=True):
        assert full == expanded(compact)
    (reaction,) = rhs.reactions_ir  # type: ignore[union-attr]
    assert reaction.propensity_ir_full == expanded(reaction.propensity_ir_reduce)


def test_changed_metadata_does_not_change_later_values() -> None:
    """The expansion uses the axes of the compilation."""
    rhs, expected = normalize_rhs(_spec()), normalize_rhs(_spec())
    rhs.meta["axes"][1]["coords"].append("new")

    assert rhs.equations_ir == expected.equations_ir


def test_threads_read_the_same_equations() -> None:
    """Threads that read one model do not build one expression twice."""
    spec = _spec(6)
    expected = [repr(item) for item in normalize_rhs(spec).equations_ir]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(4) as pool:
            for _ in range(15):
                rhs = normalize_rhs(spec)
                barrier = threading.Barrier(4)

                def read(
                    equations: Any = rhs.equations_ir,  # ruff: ignore[any-type]
                    start: threading.Barrier = barrier,
                ) -> list[Any]:
                    start.wait()
                    return list(equations)

                for job in [pool.submit(read) for _ in range(4)]:
                    job.result()
                assert [repr(item) for item in rhs.equations_ir] == expected
    finally:
        sys.setswitchinterval(interval)
