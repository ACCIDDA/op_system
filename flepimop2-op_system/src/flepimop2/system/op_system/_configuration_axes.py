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

"""Axes that a specification takes from the flepimop2 configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flepimop2.axis import Axis, AxisCollection


def _entries(spec: Mapping[str, object]) -> list[object]:
    axes = spec.get("axes")
    if isinstance(axes, Sequence) and not isinstance(axes, str):
        return list(axes)
    return []


def configured_names(spec: Mapping[str, object]) -> tuple[str, ...]:
    """Find the axes that a specification takes from the configuration.

    Returns:
        The entries of ``axes`` that are only a name.
    """
    return tuple(entry.strip() for entry in _entries(spec) if isinstance(entry, str))


def _declaration(axis: Axis) -> dict[str, object]:
    """Write an axis of the configuration as in a specification.

    Returns:
        The declaration, with the labels or the representative points.
    """
    if axis.labels is not None:
        return {"name": axis.name, "type": "categorical", "coords": list(axis.labels)}
    return {"name": axis.name, "type": "continuous", "coords": list(axis.points())}


def with_configured_axes(
    spec: Mapping[str, object], axes: AxisCollection
) -> dict[str, object]:
    """Replace each axis that is only a name by its declaration.

    Returns:
        A specification with complete axes, in the same order.

    Raises:
        ValueError: If the configuration does not declare one of the axes.
    """
    missing = [name for name in configured_names(spec) if name not in axes]
    if missing:
        msg = (
            f"the op_system spec takes the axes {', '.join(missing)} from the "
            f"configuration, which declares {', '.join(axes) or 'no axes'}"
        )
        raise ValueError(msg)
    entries = [
        _declaration(axes[entry.strip()]) if isinstance(entry, str) else entry
        for entry in _entries(spec)
    ]
    return {**spec, "axes": entries}
