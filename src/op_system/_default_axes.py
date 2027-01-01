"""op_system._default_axes.

Write the default axes of the states into the names of the states.

With ``default_state_axes: [age, vax]``, the entry ``S`` of ``state`` means
``S[age,vax]``. This happens before any other step, so the compiled system is that of
the written-out specification.
"""

from __future__ import annotations

from collections.abc import Mapping as _MappingABC
from typing import TYPE_CHECKING, Any, Final

from op_system._errors import InvalidRhsSpecError
from op_system._helpers import _ensure_str_list

if TYPE_CHECKING:
    from collections.abc import Mapping

KEY: Final = "default_state_axes"


def apply_default_axes(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    """Give the default axes to each state without brackets.

    Args:
        spec: Raw specification.

    Returns:
        ``spec`` itself without the key, and otherwise a copy in which every state has
        its axes and the key is gone.

    Raises:
        InvalidRhsSpecError: If an axis is unknown or repeated, if ``state_axes`` is
            also given, or if a state is written out for one coordinate.

    Examples:
        >>> spec = {
        ...     "axes": [{"name": "age"}, {"name": "vax"}],
        ...     "state": ["S", "D[age]", "W[]"],
        ...     "default_state_axes": ["age", "vax"],
        ... }
        >>> apply_default_axes(spec)["state"]
        ['S[age,vax]', 'D[age]', 'W']
    """
    if spec.get(KEY) is None:
        return spec
    default = _ensure_str_list(spec[KEY], name=KEY)
    if not default or len(set(default)) != len(default):
        raise InvalidRhsSpecError(detail=f"{KEY} must list distinct axes")
    if spec.get("state_axes") is not None:
        raise InvalidRhsSpecError(
            detail=f"give {KEY} or state_axes, because both set the axes of a state"
        )
    declared = [
        str(axis.get("name")).strip()
        for axis in spec.get("axes") or ()
        if isinstance(axis, _MappingABC)
    ]
    for axis in default:
        if axis not in declared:
            raise InvalidRhsSpecError(detail=f"{KEY} references unknown axis {axis!r}")
    states = []
    for name in _ensure_str_list(spec.get("state"), name="state"):
        if "[" in name:
            base, _, axes = name.partition("[")
            states.append(base.strip() if axes.strip() == "]" else name)
            continue
        pinned = next((axis for axis in declared if f"__{axis}_" in name), None)
        if pinned is not None:
            raise InvalidRhsSpecError(
                detail=(
                    f"state {name!r} seems to be written out for one coordinate of "
                    f"{pinned!r}, so it cannot have the axes of {KEY}; write "
                    f"{name + '[]'!r} if it has no axes"
                )
            )
        states.append(f"{name}[{','.join(default)}]")
    return {key: value for key, value in spec.items() if key != KEY} | {"state": states}
