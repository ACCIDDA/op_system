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


def _requests(axis: dict[str, Any], **configured: dict[str, Any]) -> set[str]:
    name = axis["name"]
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [axis],
            "state": [f"S[{name}]"],
            "equations": {f"S[{name}]": f"-b[{name}] * S[{name}]"},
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


def test_other_coordinates_give_a_warning() -> None:
    """A function of age would use 33 for the cell of age 50."""
    grid = AGE_GRID | {"domain": [0, 40]}
    with pytest.warns(FutureWarning, match="example 50 and 33.3333 at position 2"):
        assert _requests(AGES, age=grid) == {"b"}
