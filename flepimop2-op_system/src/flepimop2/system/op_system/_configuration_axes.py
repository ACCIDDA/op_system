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

import re
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flepimop2.axis import Axis, AxisCollection

_BRACKET = re.compile(r"\[([^\[\]]*)\]")
# ``age``, ``age:a`` or ``age=young``
_INDEX = re.compile(r"\s*([^\W\d]\w*)\s*(?:([:=])\s*(\w+))?.*", re.DOTALL)
# ``age=a`` among the arguments of a sum
_BINDING = re.compile(r"\b([^\W\d]\w*)\s*=\s*([^\W\d]\w*)\b")


def _strings(value: object) -> Iterator[str]:
    """Yield all strings of a specification, and the keys of its mappings."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, Sequence):
        for item in value:
            yield from _strings(item)


def undeclared_axes(spec: Mapping[str, object]) -> frozenset[str]:
    """Find the axes that a specification uses in brackets but does not declare.

    Variables of a sum, such as ``a`` in ``sum_over(b[age:a], age=a)``, are not axes.

    Returns:
        The names of the axes.
    """
    declared = spec.get("axes")
    names = {
        str(axis["name"]).strip()
        for axis in (declared if isinstance(declared, Sequence) else ())
        if isinstance(axis, Mapping) and "name" in axis
    }
    texts = list(_strings({key: item for key, item in spec.items() if key != "axes"}))
    axes: set[str] = set()
    bare: set[str] = set()
    variables: set[str] = set()
    for text in texts:
        for content in _BRACKET.findall(text):
            for part in content.split(","):
                index = _INDEX.fullmatch(part)
                if index is None:
                    continue
                name, separator, variable = index.groups()
                (axes if separator else bare).add(name)
                if separator == ":":
                    variables.add(variable)
    for text in texts:
        for name, variable in _BINDING.findall(text):
            if variable in bare | variables:
                axes.add(name)
                variables.add(variable)
    return frozenset((axes | (bare - variables)) - names)


def _declaration(axis: Axis) -> dict[str, object]:
    """Write an axis of the configuration as in a specification.

    Returns:
        The declaration, with the labels or the representative points.
    """
    if axis.labels is not None:
        return {"name": axis.name, "type": "categorical", "coords": list(axis.labels)}
    return {"name": axis.name, "type": "continuous", "coords": list(axis.points())}


def configured_axes(
    names: frozenset[str], axes: AxisCollection
) -> list[dict[str, object]]:
    """Take the named axes from the configuration, in its order.

    Returns:
        Declarations for the ``axes`` of a specification.
    """
    return [_declaration(axis) for axis in axes.values() if axis.name in names]
