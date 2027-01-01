# flepimop2-op_system: Operator-Partitioned System Provider for flepimop2
# Copyright (C) 2026  Joshua Macdonald, Carl Pearson, Timothy Willard
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Axes that a specification takes from the configuration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from flepimop2.axis import AxisCollection
from pydantic import ValidationError

from flepimop2.system.op_system import OpSystemSystem
from flepimop2.system.op_system._configuration_axes import (  # ruff: ignore[import-private-name]
    undeclared_axes,
)

CONFIGURATION: dict[str, Any] = {
    "loc": {"kind": "categorical", "labels": ["a", "b", "c"]},
    "age": {"kind": "categorical", "labels": ["young", "old"]},
    "time": {"kind": "continuous", "domain": [-5, 15], "size": 2},
    "x": {"kind": "continuous", "domain": [1, 100], "size": 4, "spacing": "log"},
    "other": {"kind": "categorical", "labels": ["unused"]},
}
AXES = AxisCollection.from_config(CONFIGURATION)
DECLARED = {
    "loc": {"name": "loc", "coords": ["a", "b", "c"]},
    "age": {"name": "age", "coords": ["young", "old"]},
    "time": {"name": "time", "type": "continuous", "coords": [0.0, 10.0]},
    "x": {"name": "x", "type": "continuous", "coords": list(AXES["x"].points())},
}
DECAY = {
    "kind": "expr",
    "state": ["S[age]"],
    "equations": {"S[age]": "-b[age] * S[age]"},
}
INFECTION = {
    "kind": "transitions",
    "state": ["S[age,loc]", "I[age,loc]"],
    "aliases": {
        "foi[age]": "beta[time] * sum_over(C[age,age:s] * I[age:s,loc:l], age=s, loc=l)"
    },
    "transitions": [{"from": "S[age,loc]", "to": "I[age,loc]", "rate": "foi[age]"}],
    "initial_state": {
        "S[age,loc]": {"shaped": "s0", "axes": ["age", "loc"]},
        "I[age,loc]": 1.0,
    },
}
MOMENT = {
    "kind": "expr",
    "state": ["S", "u[x]"],
    "equations": {"S": "-integrate_over(u[x:i] * i, x=i) * S", "u[x]": "-u[x]"},
}


def _evaluate(system: OpSystemSystem) -> np.ndarray:
    rng = np.random.default_rng(2)
    params = {
        name: rng.random(AXES.resolve_shape(request.axes).sizes)
        for name, request in sorted(system.requested_parameters(AXES).items())
    }
    state = rng.random(len(system.option("state_names")))
    return np.asarray(system.bind(params)(np.float64(3.0), state))


@pytest.mark.parametrize(
    ("spec", "names"),
    [
        (DECAY, ["age"]),
        (INFECTION, ["loc", "age", "time"]),
        (MOMENT, ["x"]),
    ],
    ids=["decay", "infection", "moment"],
)
def test_one_declaration_gives_the_same_model(
    spec: dict[str, Any], names: list[str]
) -> None:
    """The model is the same as with the axes in both places."""
    full = OpSystemSystem(spec=spec | {"axes": [DECLARED[name] for name in names]})
    short = OpSystemSystem(spec=dict(spec))
    short.model_state(AXES)
    assert short.requested_parameters(AXES) == full.requested_parameters(AXES)
    for option in ("state_names", "initial_state", "axis_sizes", "state_shape"):
        assert short.option(option) == full.option(option)
    np.testing.assert_array_equal(_evaluate(short), _evaluate(full))
    # A spec may declare some of its axes.
    part = OpSystemSystem(spec=spec | {"axes": [DECLARED[names[0]]]})
    np.testing.assert_array_equal(_evaluate(part), _evaluate(full))
    assert "axes" not in short.spec


def test_time_axis_of_a_parameter_that_compiles_without_it() -> None:
    """Without its axis the parameter was not requested at all."""
    spec = {"kind": "expr", "state": ["S"], "equations": {"S": "-b[time] * S"}}
    requests = OpSystemSystem(spec=spec).requested_parameters(AXES)
    assert requests["b"].axes == ("time",)


def test_before_the_axes_are_known() -> None:
    """Every use of the model says which axis is missing."""
    system = OpSystemSystem(spec=DECAY)
    for use in (
        system.bind,
        lambda: system.option("state_names", None),
        lambda: system.requested_parameters(AxisCollection()),
        lambda: system.model_state(AxisCollection()),
    ):
        with pytest.raises(ValueError, match="does not declare: age"):
            use()
    assert _evaluate(system).shape == (2,)


def test_declared_axes_keep_errors_at_construction() -> None:
    """Only a spec with an undeclared axis waits for the configuration."""
    spec = DECAY | {"axes": [DECLARED["age"]], "equations": {}}
    with pytest.raises(ValidationError, match="Missing equation"):
        OpSystemSystem(spec=spec)


def test_other_axes_give_another_model() -> None:
    """The model follows the axes that it last received."""
    system = OpSystemSystem(spec=DECAY, options={"mine": 1})
    _evaluate(system)
    bound = system.bind({"b": np.ones(2)})
    three = {"age": {"kind": "categorical", "labels": ["x", "y", "z"]}}
    system.requested_parameters(AxisCollection.from_config(three))
    assert len(system.option("state_names")) == 3
    assert system.option("mine") == 1
    np.testing.assert_array_equal(bound(np.float64(0), np.ones(2)), [-1, -1])


def test_same_axes_do_not_compile_again() -> None:
    """Repeated calls keep the compiled model."""
    system = OpSystemSystem(spec=DECAY)
    system.requested_parameters(AXES)
    before = system.option("unflatten")
    system.model_state(AXES)
    assert system.option("unflatten") is before


@pytest.mark.parametrize(
    ("expression", "names"),
    [
        ("b[age] * S", {"age"}),
        ("sum_over(b[age:a], age=a)", {"age"}),
        ("sum_over(b[a] * c[loc], age=a)", {"age", "loc"}),
        ("apply_along(K[x,x:y] * u[x:y], x=y, kernel=sum)", {"x"}),
        ("b[age=young, loc]", {"age", "loc"}),
        ("b[0] + max(c, d)", set()),
    ],
)
def test_undeclared_axes(expression: str, names: set[str]) -> None:
    """Variables of sums, positions and other arguments are not axes."""
    spec = {"equations": {"S": expression}}
    assert undeclared_axes(spec) == names
    declared = {"axes": [{"name": name} for name in names]}
    assert undeclared_axes(spec | declared) == set()
