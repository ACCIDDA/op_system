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

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from flepimop2.axis import AxisCollection
from flepimop2.configuration import ConfigurationModel
from flepimop2.engine.wrapper import WrapperEngine
from flepimop2.simulator import Simulator
from flepimop2.system.abc import SystemABC
from pydantic import ValidationError

from flepimop2.system.op_system import OpSystemSystem

if TYPE_CHECKING:
    from pathlib import Path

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
def test_names_give_the_same_model_as_declarations(
    spec: dict[str, Any], names: list[str]
) -> None:
    """The model is the same as with the axes in both places."""
    full = OpSystemSystem(spec=spec | {"axes": [DECLARED[name] for name in names]})
    for axes in (names, [DECLARED[names[0]], *names[1:]]):
        short = OpSystemSystem(spec=spec | {"axes": axes})
        short.set_axes(AXES)
        for option in ("state_names", "initial_state", "axis_sizes", "state_shape"):
            assert short.option(option) == full.option(option)
        assert short.requested_parameters(AXES) == full.requested_parameters(AXES)
        np.testing.assert_array_equal(_evaluate(short), _evaluate(full))
        assert short.spec["axes"] == axes


@pytest.mark.parametrize("method", ["model_state", "requested_parameters"])
def test_other_methods_also_receive_the_axes(method: str) -> None:
    """Versions of flepimop2 without ``set_axes`` only call these."""
    system = OpSystemSystem(spec=DECAY | {"axes": ["age"]})
    getattr(system, method)(AXES)
    assert len(system.option("state_names")) == 2


def test_before_the_axes_are_known() -> None:
    """Every use of the model says which axis is missing, also in a copy."""
    original = OpSystemSystem(spec=DECAY | {"axes": ["age"]}, options={"mine": 1})
    for system in (original, copy.deepcopy(original), original.model_copy()):
        for use in (
            system.bind,
            lambda system=system: system.step(0.0, np.ones(2), b=np.ones(2)),
            lambda system=system: system.option("state_names", None),
        ):
            with pytest.raises(ValueError, match=r"takes the axes age .* set_axes"):
                use()
        with pytest.raises(ValueError, match=r"axes age .* declares no axes"):
            system.requested_parameters(AxisCollection())
        assert _evaluate(system).shape == (2,)
        assert system.option("mine") == 1


def test_declared_axes_keep_errors_at_construction() -> None:
    """Only a spec that takes an axis waits for the configuration."""
    spec = DECAY | {"equations": {}}
    with pytest.raises(ValidationError, match="Missing equation"):
        OpSystemSystem(spec=spec | {"axes": [DECLARED["age"]]})
    system = OpSystemSystem(spec=spec | {"axes": ["age"]})
    with pytest.raises(ValueError, match="Missing equation"):
        system.set_axes(AXES)
    with pytest.raises(ValueError, match="has not received them"):
        system.option("state_names")


def test_undeclared_axis_is_an_error_at_construction() -> None:
    """An axis is never taken from the configuration without its name."""
    with pytest.raises(ValidationError, match="age"):
        OpSystemSystem(spec=DECAY)


def test_other_axes_are_refused() -> None:
    """A compiled model keeps its axes."""
    system = OpSystemSystem(spec=DECAY | {"axes": ["age"]})
    system.set_axes(AXES)
    before = system.option("unflatten")
    system.set_axes(AXES)
    assert system.option("unflatten") is before
    other = {"age": {"kind": "categorical", "labels": ["old", "young"]}}
    with pytest.raises(ValueError, match="build a new system"):
        system.set_axes(AxisCollection.from_config(other))
    with pytest.raises(ValueError, match="takes the axes age"):
        system.set_axes(AxisCollection())


@pytest.mark.skipif(
    not hasattr(SystemABC, "set_axes"), reason="flepimop2 does not pass the axes early"
)
def test_engine_reads_options_during_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The simulator passes the axes before the engine validates the system."""
    seen: list[object] = []

    def validate_system(_engine: WrapperEngine, system: SystemABC) -> None:
        seen.append(system.option("axis_sizes")["age"])

    monkeypatch.setattr(WrapperEngine, "validate_system", validate_system)
    script = tmp_path / "engine.py"
    script.write_text("def runner(*args, **kwargs):\n    return None\n")
    config = ConfigurationModel.model_validate({
        "axes": CONFIGURATION,
        "systems": {
            "s": {
                "module": "op_system",
                "state_change": "flow",
                "spec": DECAY | {"axes": ["age"]},
            }
        },
        "engines": {
            "e": {"module": "wrapper", "state_change": "flow", "script": script}
        },
        "backends": {"b": {"module": "csv", "root": tmp_path}},
        "parameters": {"b": {"module": "fixed", "value": 1.0}},
        "simulate": {
            "run": {"system": "s", "engine": "e", "backend": "b", "times": [0.0, 1.0]}
        },
    })
    Simulator.from_configuration_model(config)
    assert seen == [2]
