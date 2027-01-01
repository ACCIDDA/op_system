"""op_system._shift_models.

Pydantic models for an entry of the ``transitions`` block that uses
``coord_shift``. ``op_system._normalize_chains`` checks its axis, coordinates and
states against the specification and expands it into ordinary transitions.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Tag,
    WithJsonSchema,
    model_validator,
)

from op_system._infer_reactants import REACTANTS_AUTO
from op_system._model_tools import Text, fail, mapping_of, text
from op_system._transition_models import Reactant

_BOUNDARIES = ("absorb", "stay", "error")
_PAIR_SCHEMA = {
    "type": "object",
    "description": "One axis name with the value 'from_coord -> to_coord'.",
    "additionalProperties": {"type": "string", "pattern": "->"},
    "minProperties": 1,
    "maxProperties": 1,
}


def _optional_text(value: object) -> str | None:
    return None if value is None else text(value)


def _step(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value == 0:
        msg = f"must be a nonzero integer, not {value!r}"
        raise ValueError(msg)
    return value


def _boundary(value: object) -> object:
    if value not in _BOUNDARIES:
        msg = f"must be one of {list(_BOUNDARIES)}, not {value!r}"
        raise ValueError(msg)
    return value


_OptionalText = Annotated[
    str | None, BeforeValidator(_optional_text, json_schema_input_type=str | None)
]


class AxisShift(BaseModel):
    """Movement of every coordinate of one axis by the same number of places.

    Attributes:
        axis: Axis to move along.
        step: Places to move: positive towards the last coordinate.
        boundary: What happens to the amount that would leave the axis:
            ``"absorb"`` removes it from the system and ``"stay"`` keeps it in
            place. The default ``"error"`` asks for a choice.
        rate: Rate expression, when it is not given on the transition.

    Examples:
        >>> AxisShift(axis="age", boundary="stay").step
        1
    """

    # The schema asks for the boundary, because its default is never valid.
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra={"required": ["axis", "boundary"]},
    )

    axis: Text
    step: Annotated[int, BeforeValidator(_step)] = 1
    boundary: Annotated[
        Literal["absorb", "stay", "error"], BeforeValidator(_boundary)
    ] = "error"
    rate: _OptionalText = None

    @model_validator(mode="after")
    def _has_boundary(self) -> AxisShift:
        if self.boundary == "error":
            edge = "last" if self.step > 0 else "first"
            fail(
                f"step {self.step:+d} on axis {self.axis!r} moves the {edge} "
                f"{abs(self.step)} coordinate(s) off the axis; set boundary to "
                "'absorb' (mass leaves the system) or 'stay' (mass remains)"
            )
        return self


def shift_ends(arrow: str) -> tuple[str, str]:
    """Split the coordinates of a shift between two coordinates.

    Returns:
        The source and target coordinates.

    Raises:
        ValueError: If ``arrow`` is not written ``"from -> to"``.

    Examples:
        >>> shift_ends("young -> old")
        ('young', 'old')
    """
    ends = [part.strip() for part in arrow.split("->")]
    if len(ends) != 2 or not all(ends):
        msg = "must be 'from_coord -> to_coord'"
        raise ValueError(msg)
    return ends[0], ends[1]


def _arrow(value: object) -> str:
    if not isinstance(value, str):
        msg = "must be 'from_coord -> to_coord'"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    shift_ends(value)
    return value


def _one_axis(value: object) -> object:
    if not isinstance(value, dict) or len(value) != 1:
        msg = "must be a mapping with exactly one axis entry"
        raise ValueError(msg)
    axis, arrow = next(iter(value.items()))
    if not isinstance(axis, str):
        msg = "must name its axis with a string"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    return {axis.strip(): arrow}


def _mapping(value: object) -> object:
    if not isinstance(value, (dict, AxisShift)):
        msg = "must be a mapping"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    return value


def is_axis_shift(value: object) -> bool:
    """Tell the two forms of ``coord_shift`` apart.

    The other form is ``{axis_name: "from -> to"}``. An axis that is itself named
    ``axis`` keeps that meaning, distinguished by the arrow.

    Returns:
        Whether ``value`` has the form of an ``AxisShift``.

    Examples:
        >>> is_axis_shift({"axis": "age"}), is_axis_shift({"axis": "a -> b"})
        (True, False)
    """
    if isinstance(value, AxisShift):
        return True
    if not isinstance(value, dict) or "axis" not in value:
        return False
    axis = value["axis"]
    return not (len(value) == 1 and isinstance(axis, str) and "->" in axis)


_Shift = Annotated[
    Annotated[AxisShift, Tag("<axis>")]
    | Annotated[
        dict[str, Annotated[str, BeforeValidator(_arrow)]],
        BeforeValidator(_one_axis),
        WithJsonSchema(_PAIR_SCHEMA),
        Tag("<pair>"),
    ],
    Discriminator(lambda value: "<axis>" if is_axis_shift(value) else "<pair>"),
]


def _states(value: object) -> object:
    if not isinstance(value, (list, tuple)) or not value:
        msg = "must be a non-empty list"
        raise ValueError(msg)
    return value


def _catalysts(value: object) -> object:
    is_auto = isinstance(value, str) and value == REACTANTS_AUTO
    if value is not None and not is_auto and not isinstance(value, (list, tuple)):
        msg = f"must be a list or {REACTANTS_AUTO!r}"
        raise ValueError(msg)
    return value


_Catalysts = Annotated[
    Annotated[Literal["auto"] | None, Tag("<auto>")]
    | Annotated[tuple[Annotated[Reactant, mapping_of(Reactant)], ...], Tag("<list>")],
    Discriminator(
        lambda value: "<list>" if isinstance(value, (list, tuple)) else "<auto>"
    ),
]


class CoordShift(BaseModel):
    """One flow between coordinates of the same states.

    Attributes:
        coord_shift: ``{axis_name: "from -> to"}`` for two coordinates, or an
            ``AxisShift`` for the whole axis.
        apply_to: States that move.
        rate: Rate expression. An ``AxisShift`` may hold it instead.
        name: Prefix of the published reaction names.
        catalysts: Reactants beyond the moving state, or ``"auto"``.

    Examples:
        >>> CoordShift(coord_shift={"age": "a -> b"}, apply_to=["S"], rate="g").rate
        'g'
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    coord_shift: Annotated[_Shift, BeforeValidator(_mapping)]
    apply_to: Annotated[tuple[Text, ...], BeforeValidator(_states)]
    rate: _OptionalText = None
    name: _OptionalText = None
    catalysts: Annotated[_Catalysts, BeforeValidator(_catalysts)] = None

    @model_validator(mode="after")
    def _one_rate(self) -> CoordShift:
        shift = self.coord_shift
        nested = shift.rate if isinstance(shift, AxisShift) else None
        if self.rate is not None and nested is not None:
            fail("is given both here and in coord_shift; keep one", field="rate")
        if self.rate is None and nested is None:
            fail("must be a non-empty string", field="rate")
        return self

    def reactants(self) -> list[dict[str, Any]] | str | None:
        """Return the catalysts as written in a specification.

        Returns:
            The catalyst mappings, ``"auto"``, or ``None``.
        """
        if self.catalysts is None or isinstance(self.catalysts, str):
            return self.catalysts
        return [item.model_dump() for item in self.catalysts]
