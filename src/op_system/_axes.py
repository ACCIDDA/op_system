"""op_system._axes.

Axis normalization utilities: parse, validate, and compute metadata for
categorical and continuous axes declared in an op_system spec.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from pydantic import ValidationError

from op_system._axis_models import AXIS_ADAPTER, ContinuousAxis
from op_system._errors import InvalidRhsSpecError
from op_system._helpers import _ensure_mapping
from op_system._scientific_meta import AxisMeasure

if TYPE_CHECKING:
    from op_system._axis_models import AxisDomain, CategoricalAxis

_FIELD_RULES = frozenset({"coords", "domain.ub", "size", "type"})
_STATE_TEMPLATE_RE = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\[(.+)\]\s*")


def _normalize_bracket_key(key: str) -> str:
    """Normalize whitespace inside bracket notation.

    Strips spaces around commas and bracket edges so that user-provided keys
    like ``"u[x, y]"`` match the canonical template form ``"u[x,y]"``.
    Inputs without brackets are returned with leading/trailing whitespace
    stripped; inputs whose bracket contents do not match the template grammar
    are returned stripped but otherwise unchanged.

    Args:
        key: Input key string, possibly containing bracket notation.

    Returns:
        Canonical bracket key string.

    Examples:
        >>> _normalize_bracket_key("u[x, y]")
        'u[x,y]'
        >>> _normalize_bracket_key("  S  ")
        'S'
        >>> _normalize_bracket_key("X[ age , imm = X0 ]")
        'X[age,imm = X0]'
    """
    if "[" not in key:
        return key.strip()
    m = _STATE_TEMPLATE_RE.fullmatch(key)
    if not m:
        return key.strip()
    base = m.group(1)
    parts = [p.strip() for p in m.group(2).split(",")]
    return f"{base}[{','.join(parts)}]"


def _axis_error_text(error: ValidationError, *, where: str, ax_type: str) -> str:
    """Render Pydantic errors in the package's ``axes[0].field`` form.

    Returns:
        Every failed rule, separated by semicolons.
    """
    messages: list[str] = []
    for item in error.errors(include_url=False):
        # Location entry 0 is the union tag, not part of the specification.
        loc = item["loc"][1:]
        path = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in loc)
        if item["type"] == "missing" and loc == ("coords",):
            messages.append(f"{where} {ax_type} requires coords")
            continue
        if item["type"] == "missing":
            text = (
                "must be a non-empty string" if loc == ("name",) else "must be a number"
            )
        elif item["type"] in {"model_type", "mapping_type"}:
            text = "must be a mapping"
        else:
            text = str(item["msg"]).removeprefix("Value error, ")
        # Rules over several fields name the field at the start of the message.
        names_field = text.split(maxsplit=1)[0] in _FIELD_RULES
        messages.append(
            f"{where}{path}{'.' if not path and names_field else ' '}{text}"
        )
    return "; ".join(messages)


def _validate_axis(
    ax_map: Mapping[str, Any], *, idx: int
) -> CategoricalAxis | ContinuousAxis:
    """Apply the axis models to the fields that the declared type uses.

    Unused and unknown keys are left out here, because
    ``op_system._spec_keys`` reports them as warnings.

    Returns:
        The validated axis model.

    Raises:
        InvalidRhsSpecError: If a field or the combination of fields is invalid.
    """
    where = f"axes[{idx}]"
    ax_type = str(ax_map.get("type", "categorical")).strip().lower()
    used = ["name", "type", "coords", "units", "measure"]
    if ax_type == "continuous" and ax_map.get("coords") is None:
        used += ["domain", "size", "spacing"]
    fields = {key: ax_map[key] for key in used if key in ax_map}
    for key in ("coords", "units", "domain"):
        if fields.get(key) is None:
            fields.pop(key, None)
    if isinstance(fields.get("domain"), Mapping):
        fields["domain"] = {
            key: fields["domain"][key]
            for key in ("lb", "ub")
            if key in fields["domain"]
        }
    try:
        return AXIS_ADAPTER.validate_python(fields)
    except ValidationError as exc:
        raise InvalidRhsSpecError(
            detail=_axis_error_text(exc, where=where, ax_type=ax_type)
        ) from exc


def _compute_axis_deltas(coords: list[float], *, idx: int) -> list[float]:
    """Compute trapezoidal integration weights for a continuous axis.

    Each weight equals the half-sum of the gaps to the neighboring points
    (one-sided at the boundaries), so summing ``f(c) * w(c)`` over coords
    approximates the trapezoidal-rule integral of ``f``.

    Args:
        coords: Strictly increasing list of coordinate values.
        idx: Axis index, used in raised error messages.

    Returns:
        List of weights with the same length as ``coords``.

    Raises:
        InvalidRhsSpecError: If ``coords`` has fewer than two entries, or
            adjacent coordinates are not strictly increasing.

    Examples:
        >>> _compute_axis_deltas([0.0, 1.0, 3.0], idx=0)
        [0.5, 1.5, 1.0]
        >>> _compute_axis_deltas([0.0, 2.0], idx=0)
        [1.0, 1.0]
    """
    if len(coords) < 2:
        raise InvalidRhsSpecError(detail=f"axes[{idx}] continuous requires >=2 coords")

    deltas: list[float] = []
    for i in range(len(coords)):
        if i == 0:
            width = (coords[1] - coords[0]) / 2.0
        elif i == len(coords) - 1:
            width = (coords[-1] - coords[-2]) / 2.0
        else:
            width = (coords[i + 1] - coords[i - 1]) / 2.0
        if width <= 0.0:
            raise InvalidRhsSpecError(
                detail=f"axes[{idx}] coords must be strictly increasing for integration"
            )
        deltas.append(width)
    return deltas


def _generate_continuous_coords(axis: ContinuousAxis) -> list[float]:
    """Generate the grid declared by ``domain``, ``size`` and ``spacing``.

    Returns:
        Grid coordinates from ``domain.lb`` to ``domain.ub``.
    """
    domain = cast("AxisDomain", axis.domain)
    size = cast("int", axis.size)
    if axis.spacing == "linear":
        step = (domain.ub - domain.lb) / (size - 1)
        return [domain.lb + step * i for i in range(size)]
    ratio = (domain.ub / domain.lb) ** (1.0 / (size - 1))
    return [domain.lb * (ratio**i) for i in range(size)]


def _normalize_single_axis(
    ax_map: Mapping[str, Any],
    *,
    idx: int,
    seen: set[str],
    time_axis_name: str | None = None,
) -> dict[str, Any]:
    axis = _validate_axis(ax_map, idx=idx)
    if axis.name in seen:
        raise InvalidRhsSpecError(detail=f"duplicate axis name: {axis.name!r}")
    seen.add(axis.name)

    coords: list[Any] = (
        _generate_continuous_coords(axis)
        if isinstance(axis, ContinuousAxis) and axis.coords is None
        else list(axis.coords or ())
    )
    axis_out: dict[str, Any] = {
        "name": axis.name,
        "type": axis.type,
        "coords": coords,
        "size": len(coords),
    }
    if axis.type == "continuous":
        # A constant time table has zero temporal integration width.
        axis_out["deltas"] = (
            [0.0]
            if axis.name == time_axis_name and len(coords) == 1
            else _compute_axis_deltas(coords, idx=idx)
        )
    domain = ax_map.get("domain")
    if domain is not None:
        axis_out["domain"] = domain
    spacing = str(ax_map.get("spacing", "linear")).strip().lower()
    if spacing:
        axis_out["spacing"] = spacing
    if axis.units is not None:
        axis_out["units"] = axis.units
    if axis.measure is not None:
        axis_out["measure"] = AxisMeasure.from_mapping(axis.measure, size=len(coords))
    return axis_out


def _normalize_axes(
    raw_axes: object, *, time_axis_name: str | None = None
) -> list[dict[str, Any]]:
    """Normalize axes, allowing a singleton configured time grid.

    Returns:
        Normalized axis definitions with coords and sizes.

    Raises:
        InvalidRhsSpecError: If validation fails.
    """
    if raw_axes is None:
        return []
    if not isinstance(raw_axes, list):
        raise InvalidRhsSpecError(detail="axes must be a list of axis definitions")

    seen: set[str] = set()
    axes_out: list[dict[str, Any]] = []

    for idx, ax in enumerate(raw_axes):
        axis_out = _normalize_single_axis(
            _ensure_mapping(ax, name=f"axes[{idx}]"),
            idx=idx,
            seen=seen,
            time_axis_name=time_axis_name,
        )
        axes_out.append(axis_out)

    return axes_out
