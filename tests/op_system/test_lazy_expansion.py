"""Lazy per-cell expansion keeps large reductions cheap (#88)."""

from __future__ import annotations

import copy
import pickle  # ruff: ignore[suspicious-pickle-import]
from typing import Any

import numpy as np
import pytest

from op_system import compile_rhs, normalize_rhs
from op_system._ir import unparse_ir
from op_system._normalize_ir import _LazyAliasStrings, _LazyCells


def _routing_spec(n_imm: int) -> dict[str, Any]:
    return {
        "kind": "expr",
        "axes": [
            {"name": "vax", "coords": ["u", "v"]},
            {
                "name": "imm",
                "type": "ordinal",
                "coords": [f"x{i}" for i in range(n_imm)],
            },
        ],
        "state": ["X[vax, imm]"],
        "equations": {
            "X[vax, imm]": (
                "apply_along(K[imm:i, imm] * X[vax, imm:i], imm=i, kernel=sum)"
                " - X[vax, imm] * apply_along(K[imm, imm:j], imm=j, kernel=sum)"
            )
        },
    }


def _square(index: int, value: int) -> int:
    return value * value + index


def test_lazy_cells_behave_like_tuples() -> None:
    """Lazy cells index, slice, compare, hash, and pickle like tuples."""
    cells = _LazyCells((1, 2, 3, 4), _square)
    assert len(cells) == 4
    assert cells[1] == 5
    assert cells[-1] == 19
    assert isinstance(cells[1:3], _LazyCells)
    assert tuple(cells[1:3]) == (5, 11)
    assert cells == (1, 5, 11, 19)
    assert hash(cells) == hash((1, 5, 11, 19))
    restored = pickle.loads(pickle.dumps(cells))  # ruff: ignore[suspicious-pickle-usage]
    assert restored == (1, 5, 11, 19)
    assert isinstance(restored, tuple)


def test_routing_reduction_expands_only_cells_that_are_read() -> None:
    """Normalization and vectorized compile leave most cells unexpanded."""
    rhs = normalize_rhs(_routing_spec(30))
    compiled = compile_rhs(rhs)
    assert isinstance(rhs.equations_ir, _LazyCells)
    built = len(rhs.equations_ir._cache)  # ruff: ignore[private-member-access]
    assert built < len(rhs.state_names) // 4

    rng = np.random.default_rng(0)
    kernel = rng.uniform(0.0, 1.0, size=(30, 30))
    state = rng.uniform(1.0, 2.0, size=(2, 30))
    assert compiled.pytree_eval_fn is not None
    derivative = compiled.pytree_eval_fn(0.0, {"X": state}, K=kernel)["X"]
    expected = state @ kernel - state * kernel.sum(axis=1)
    np.testing.assert_allclose(derivative, expected, rtol=1e-12, atol=1e-12)


def test_history_flag_follows_the_raw_spec() -> None:
    """Specs without history helpers are flagged so compile skips the scan."""
    plain = normalize_rhs(_routing_spec(3))
    assert plain.meta["op_system_may_have_history"] is False
    delayed = {
        "kind": "expr",
        "axes": [{"name": "loc", "coords": ["a", "b"]}],
        "state": ["x[loc]", "I[loc]"],
        "equations": {
            "x[loc]": (
                "convolve_history(I[loc] * beta, kernel=gamma, window=14, "
                "kernel_shape=3, kernel_scale=2)"
            ),
            "I[loc]": "0.0",
        },
    }
    history_rhs = normalize_rhs(delayed)
    assert history_rhs.meta["op_system_may_have_history"] is True
    assert compile_rhs(history_rhs).history_requirements


def test_every_cell_has_its_aliases_inlined() -> None:
    """A cell expanded on its own does not reuse what was cached for a freed one."""
    names = ("loc", "age", "imm")
    spec: dict[str, Any] = {
        "kind": "expr",
        "axes": [{"name": a, "coords": [f"{a}{i}" for i in range(4)]} for a in names],
        "state": ["X[loc, age, imm]", "E[loc, age]"],
        "aliases": {"f[loc]": "sum_over(X[loc, age:a, imm:m], age=a, imm=m)"},
        "equations": {
            "X[loc, age, imm]": "-f[loc]*X[loc, age, imm]",
            "E[loc, age]": "f[loc]*sum_over(X[loc, age, imm:m], imm=m)",
        },
    }
    first = list(normalize_rhs(spec).equations)
    assert not [text for text in first if "f__" in text]
    assert list(normalize_rhs(spec).equations) == first


def test_alias_text_does_not_come_from_another_expression() -> None:
    """Aliases are rendered later, when memory of the equations can be in use again."""
    for size in range(2, 42):
        rhs = normalize_rhs({
            "kind": "transitions",
            "axes": [
                {"name": "a", "coords": [f"c{i}" for i in range(size)]},
                {"name": "s", "coords": ["x", "y"]},
            ],
            "state": ["T[a,s]", "D[a,s]", "Z"],
            "aliases": {
                "f0": "D[a:c1,s:x]",
                "f1[a]": "sum_over(f0*c, a=j)",
                "g[s,a]": "np.exp(-f0)*(Z*D[a,s])",
            },
            "transitions": [
                {"from": "T[a,s]", "to": "D[a,s]", "rate": "f1[a]"},
                {"to": "Z", "rate": "f0"},
            ],
        })
        for name, text in rhs.aliases.items():
            assert text == unparse_ir(rhs.aliases_ir[name])


@pytest.mark.parametrize("copier", ["pickle", "deepcopy"])
def test_copy_does_not_keep_the_cache_of_alias_texts(copier: str) -> None:
    """The keys of the cache are addresses, which are others in a copy."""
    aliases = normalize_rhs({
        "kind": "expr",
        "axes": [{"name": "a", "coords": ["x", "y", "z"]}],
        "state": ["T[a]"],
        "aliases": {"f[a]": "k*T[a]"},
        "equations": {"T[a]": "-f[a]"},
    }).aliases
    expected = dict(aliases)
    assert isinstance(aliases, _LazyAliasStrings)
    assert aliases._memo  # ruff: ignore[private-member-access]
    copied = (
        copy.deepcopy(aliases)
        if copier == "deepcopy"
        else pickle.loads(pickle.dumps(aliases))  # ruff: ignore[suspicious-pickle-usage]
    )
    assert not copied._memo  # ruff: ignore[private-member-access]
    assert dict(copied) == expected
