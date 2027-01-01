"""op_system._axis_models.

Pydantic models for the ``axes`` block. They hold the structural rules for one
axis; ``op_system._axes`` applies them to raw specifications and derives
coordinates, integration weights and metadata.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal, NoReturn

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    TypeAdapter,
    model_validator,
)
from pydantic_core import PydanticCustomError

from op_system._errors import InvalidRhsSpecError
from op_system._scientific_meta import AxisMeasure

AXIS_TYPE_MESSAGE = "must be 'categorical', 'ordinal', or 'continuous'"


def _fail(message: str, *, field: str = "") -> NoReturn:
    """Reject an axis by a rule over several fields.

    Args:
        message: The rule that does not hold.
        field: Field to report, or empty for the axis as a whole.

    Raises:
        PydanticCustomError: Always.
    """
    context = {"message": message, "field": field}
    error_type = "axis_rule"
    # Pydantic fills the template from the context.
    template = "{message}"  # ruff: ignore[missing-f-string-syntax]
    raise PydanticCustomError(error_type, template, context)


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = "must be a non-empty string"
        raise ValueError(msg)
    return value.strip()


def _label(value: object) -> str:
    # ``str(value)`` keeps the established names of ``(str, Enum)`` labels.
    _text(value)
    return str(value).strip()


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = "must be a number"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    try:
        return float(value)
    except OverflowError as exc:
        msg = "must fit in a 64-bit float"
        raise ValueError(msg) from exc


def _non_empty_list(value: object) -> object:
    if not isinstance(value, (list, tuple)) or not value:
        msg = "must be a non-empty list"
        raise ValueError(msg)
    return value


def _grid_size(value: object) -> int:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or (isinstance(value, float) and not value.is_integer())
    ):
        msg = "must be an integer >= 2"
        raise ValueError(msg)
    if value < 2:
        msg = "must be >= 2"
        raise ValueError(msg)
    return int(value)


def _lower(value: object) -> str:
    return str(value).strip().lower()


def _spacing(value: object) -> str:
    spacing = _lower(value)
    if spacing not in {"linear", "log", "geom"}:
        msg = "must be one of ['geom', 'linear', 'log']"
        raise ValueError(msg)
    return spacing


def _check_measure(measure: object, *, size: int) -> None:
    if measure is None:
        return
    try:
        AxisMeasure.from_mapping(measure, size=size)
    except InvalidRhsSpecError as exc:
        _fail(str(exc.detail))


_Text = Annotated[str, BeforeValidator(_text)]
_Label = Annotated[str, BeforeValidator(_label)]
_Number = Annotated[float, BeforeValidator(_number)]


class _AxisModel(BaseModel):
    """Settings and fields shared by every axis type."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: _Text = Field(description="Unique axis name used in state templates.")
    units: _Text | None = Field(default=None, description="Coordinate units.")
    measure: Any = Field(
        default=None,
        description="Physical measure: kind, optional units, and weights.",
    )


class AxisDomain(BaseModel):
    """Closed interval from which a continuous grid is generated.

    Attributes:
        lb: Lower bound.
        ub: Upper bound, greater than ``lb``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lb: _Number
    ub: _Number


def _domain(value: object) -> object:
    if not isinstance(value, (dict, AxisDomain)):
        msg = "must be a mapping"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    return value


class CategoricalAxis(_AxisModel):
    """Axis with named coordinates.

    Attributes:
        type: ``"categorical"``, or ``"ordinal"`` when coordinate order matters.
        coords: Unique coordinate labels in order.

    Examples:
        >>> CategoricalAxis(name="age", coords=["young", "old"]).coords
        ('young', 'old')
    """

    type: Annotated[Literal["categorical", "ordinal"], BeforeValidator(_lower)] = (
        "categorical"
    )
    coords: Annotated[tuple[_Label, ...], BeforeValidator(_non_empty_list)]

    @model_validator(mode="after")
    def _unique(self) -> CategoricalAxis:
        if len(set(self.coords)) != len(self.coords):
            _fail("must be unique", field="coords")
        _check_measure(self.measure, size=len(self.coords))
        return self


class ContinuousAxis(_AxisModel):
    """Numeric axis given by its coordinates or by a generated grid.

    Attributes:
        type: Always ``"continuous"``.
        coords: Non-decreasing coordinates. When given, the grid fields are unused.
        domain: Interval of the generated grid.
        size: Number of grid points, at least 2.
        spacing: ``"linear"``, or ``"log"``/``"geom"`` for a geometric grid, which
            needs positive bounds.

    Examples:
        >>> axis = ContinuousAxis(
        ...     name="x", type="continuous", domain={"lb": 1, "ub": 100}, size=3
        ... )
        >>> axis.spacing
        'linear'
    """

    type: Annotated[Literal["continuous"], BeforeValidator(_lower)]
    coords: Annotated[tuple[_Number, ...], BeforeValidator(_non_empty_list)] | None = (
        None
    )
    domain: Annotated[AxisDomain, BeforeValidator(_domain)] | None = None
    size: Annotated[int, BeforeValidator(_grid_size)] | None = None
    spacing: Annotated[Literal["linear", "log", "geom"], BeforeValidator(_spacing)] = (
        "linear"
    )

    @model_validator(mode="after")
    def _grid(self) -> ContinuousAxis:
        if self.coords is not None:
            if any(b < a for a, b in zip(self.coords, self.coords[1:], strict=False)):
                _fail("must be non-decreasing for continuous axes", field="coords")
            _check_measure(self.measure, size=len(self.coords))
            return self
        if self.domain is None:
            _fail("continuous requires domain.lb and domain.ub when coords are absent")
        if self.domain.ub <= self.domain.lb:
            _fail("must be greater than lb", field="domain.ub")
        if self.size is None:
            _fail("must be an integer >= 2", field="size")
        if self.spacing != "linear" and (self.domain.lb <= 0 or self.domain.ub <= 0):
            _fail("log/geom spacing requires positive lb/ub")
        _check_measure(self.measure, size=self.size)
        return self


def _axis_kind(value: object) -> str | None:
    """Choose the axis model from the declared type, categorical by default.

    Returns:
        ``"named"``, ``"continuous"``, or ``None`` for an unsupported type.
    """
    declared = (
        value.get("type", "categorical")
        if isinstance(value, Mapping)
        else getattr(value, "type", None)
    )
    kind = _lower(declared)
    if kind in {"categorical", "ordinal"}:
        return "named"
    return kind if kind == "continuous" else None


Axis = Annotated[
    Annotated[CategoricalAxis, Tag("named")]
    | Annotated[ContinuousAxis, Tag("continuous")],
    Discriminator(
        _axis_kind,
        custom_error_type="axis_type",
        custom_error_message=AXIS_TYPE_MESSAGE,
        custom_error_context={"field": "type"},
    ),
]
"""One entry of the ``axes`` block: a categorical, ordinal or continuous axis."""

AXIS_ADAPTER: TypeAdapter[CategoricalAxis | ContinuousAxis] = TypeAdapter(Axis)
