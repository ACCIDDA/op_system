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

"""The axes of a specification and of its configuration."""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from flepimop2.axis import AxisCollection

from flepimop2.system.op_system import OpSystemSystem

AGES = {"name": "age", "type": "continuous", "coords": [10.0, 30.0, 50.0]}
PLACES = {"name": "loc", "coords": ["a", "b"]}
AGE_GRID = {"kind": "continuous", "domain": [0, 60], "size": 3}


LOG_GRID = {"kind": "continuous", "domain": [1, 1e8], "size": 8, "spacing": "log"}
LOG_POINTS = [float(f"{10 ** (i + 0.5):.8g}") for i in range(8)]


def _requests(
    axis: dict[str, Any], *, rate: str | None = None, **configured: dict[str, Any]
) -> set[str]:
    name = axis["name"]
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [axis],
            "state": [f"S[{name}]"],
            "equations": {f"S[{name}]": f"-{rate or f'b[{name}]'} * S[{name}]"},
        }
    )
    axes = AxisCollection.from_config(configured)
    return set(system.requested_parameters(axes))


@pytest.mark.parametrize(
    ("axis", "configured"),
    [
        (AGES, {"age": AGE_GRID}),
        (PLACES, {"loc": {"kind": "categorical", "labels": ["a", "b"]}}),
        # Labels of age groups are not coordinates.
        (AGES, {"age": {"kind": "categorical", "labels": ["x", "y", "z"]}}),
        # Rounded coordinates.
        (
            AGES | {"coords": [16.667, 50.0, 83.333]},
            {"age": AGE_GRID | {"domain": [0, 100]}},
        ),
        # Rounded coordinates, with very different distances.
        (AGES | {"coords": LOG_POINTS}, {"age": LOG_GRID}),
        # Numbers as labels.
        ({"name": "age", "coords": ["10", "30", "50"]}, {"age": AGE_GRID}),
        (PLACES, {"loc": {"kind": "categorical", "labels": ["a ", "b"]}}),
        # flepimop2 reports a missing axis when it builds a parameter.
        (AGES, {}),
        (AGES, {"loc": {"kind": "categorical", "labels": ["a"]}}),
    ],
)
def test_matching_axes(axis: dict[str, Any], configured: dict[str, Any]) -> None:
    """Nothing is reported if the two say the same."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _requests(axis, **configured) == {"b"}


@pytest.mark.parametrize(
    ("axis", "configured", "message"),
    [
        (AGES, {"age": AGE_GRID | {"size": 4}}, "different sizes: 3 and 4"),
        (
            PLACES,
            {"loc": {"kind": "categorical", "labels": ["a", "c"]}},
            "different labels: 'b' and 'c'",
        ),
        (
            PLACES,
            {"loc": {"kind": "categorical", "labels": ["b", "a"]}},
            "different labels: 'a' and 'b'",
        ),
    ],
)
def test_other_cells_are_an_error(
    axis: dict[str, Any], configured: dict[str, Any], message: str
) -> None:
    """A parameter array would belong to other cells."""
    with pytest.raises(ValueError, match=message):
        _requests(axis, **configured)


@pytest.mark.parametrize(
    "axis", [AGES, {"name": "age", "coords": ["10", "30", "50"]}], ids=str
)
def test_other_coordinates_give_a_warning(axis: dict[str, Any]) -> None:
    """A function of age would use 33 for the cell of age 50."""
    grid = AGE_GRID | {"domain": [0, 40]}
    with pytest.warns(FutureWarning, match=r"50 and 33\.33333333 at position 2"):
        assert _requests(axis, age=grid) == {"b"}


def test_a_small_difference_is_visible() -> None:
    """The message shows enough digits for large coordinates."""
    days = {"name": "day", "type": "continuous", "coords": [738000.0, 738001.0]}
    grid = {"kind": "continuous", "domain": [737999.6, 738001.6], "size": 2}
    with pytest.warns(FutureWarning, match=r"738000 and 738000\.1 "):
        _requests(days, day=grid)


@pytest.mark.parametrize(
    "configured", [AGE_GRID | {"size": 5}, {"kind": "categorical", "labels": ["x"]}]
)
def test_axes_without_a_parameter_are_not_compared(configured: dict[str, Any]) -> None:
    """The configuration may declare the axis for another system."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _requests(AGES, rate="b", age=configured) == {"b"}


def test_time_axis_of_a_parameter() -> None:
    """A time-varying parameter is compared too, although no state has its axis."""
    times = {"name": "time", "type": "continuous", "coords": [0.0, 30.0, 60.0]}
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [times],
            "state": ["S"],
            "equations": {"S": "-b[time] * S"},
        }
    )
    grid = {"kind": "continuous", "domain": [-15, 75], "size": 3}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        system.requested_parameters(AxisCollection.from_config({"time": grid}))
    with pytest.raises(ValueError, match="different sizes: 3 and 4"):
        system.requested_parameters(
            AxisCollection.from_config({"time": grid | {"size": 4}})
        )
