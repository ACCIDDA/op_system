"""op_system._normalize_kernels.

Kernel, operator, state-axes, and apply_along normalization helpers.

These functions validate and normalize the ``kernels``, ``operators``,
``state_axes``, and ``apply_along`` portions of an op_system RHS spec.
They are pure helpers — all public entry points remain in ``_normalize.py``.
"""

from __future__ import annotations

from collections.abc import Mapping as _MappingABC
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

if TYPE_CHECKING:
    from collections.abc import Collection

    from op_system._operator_models import KernelTransfer

from op_system._axes import _compute_axis_deltas
from op_system._errors import InvalidRhsSpecError
from op_system._helpers import _ensure_mapping
from op_system._kernel_models import Kernel
from op_system._model_tools import error_text, known_fields
from op_system._operator_models import (
    OPERATOR,
    AxisKernelOperator,
    JumpIntegralOperator,
    known_operator_fields,
    write_operator,
)
from op_system._templates import (
    build_axis_lookup,
    expand_selector,
    parse_selector,
)

# ---------------------------------------------------------------------------
# Kernel form registry
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# State-axes normalization
# ---------------------------------------------------------------------------


def _normalize_state_axes(
    raw_state_axes: object,
    *,
    axis_names: set[str],
    state_set: set[str],
) -> dict[str, tuple[str, ...]]:
    """Normalize mapping of state -> list of axis names.

    Returns:
        Mapping of state names to tuples of axis names.

    Raises:
        InvalidRhsSpecError: If validation fails.
    """
    if raw_state_axes is None:
        return {}
    mapping = _ensure_mapping(raw_state_axes, name="state_axes")
    out: dict[str, tuple[str, ...]] = {}
    for state, axes in mapping.items():
        if state not in state_set:
            raise InvalidRhsSpecError(detail=f"state_axes key {state!r} not in state")
        if not isinstance(axes, (list, tuple)) or not axes:
            raise InvalidRhsSpecError(
                detail=f"state_axes[{state!r}] must be a non-empty list of axis names"
            )
        resolved: list[str] = []
        seen: set[str] = set()
        for i, ax in enumerate(axes):
            if not isinstance(ax, str) or not ax.strip():
                raise InvalidRhsSpecError(
                    detail=f"state_axes[{state!r}][{i}] must be a non-empty string"
                )
            ax_name = ax.strip()
            if ax_name not in axis_names:
                raise InvalidRhsSpecError(
                    detail=f"state_axes[{state!r}] references unknown axis {ax_name!r}"
                )
            if ax_name in seen:
                raise InvalidRhsSpecError(
                    detail=f"state_axes[{state!r}] contains duplicate axis {ax_name!r}"
                )
            seen.add(ax_name)
            resolved.append(ax_name)
        out[state] = tuple(resolved)
    return out


# ---------------------------------------------------------------------------
# Kernel normalization
# ---------------------------------------------------------------------------


def _read_kernel(raw: object, *, idx: int, axis_names: set[str]) -> Kernel:
    """Apply the kernel model and check the axes that it names.

    Returns:
        The validated kernel.

    Raises:
        InvalidRhsSpecError: If a field is invalid or an axis is not declared.
    """
    where = f"kernels[{idx}]"
    fields = known_fields(_ensure_mapping(raw, name=where), Kernel)
    try:
        kernel = Kernel.model_validate(fields)
    except ValidationError as exc:
        detail = error_text(
            exc, where=where, missing={("name",): "must be a non-empty string"}
        )
        raise InvalidRhsSpecError(detail=detail) from exc
    for axis in kernel.axes or ():
        if axis not in axis_names:
            raise InvalidRhsSpecError(
                detail=f"{where} references unknown axis {axis!r}"
            )
    return kernel


def _normalize_kernels(
    raw_kernels: object,
    *,
    axis_names: set[str],
) -> list[dict[str, Any]]:
    """Normalize kernel metadata.

    Returns:
        List of normalized kernel definitions.

    Raises:
        InvalidRhsSpecError: If validation fails.
    """
    if raw_kernels is None:
        return []
    if not isinstance(raw_kernels, list):
        raise InvalidRhsSpecError(detail="kernels must be a list")

    seen: set[str] = set()
    out: list[dict[str, Any]] = []

    for idx, mk in enumerate(raw_kernels):
        kernel = _read_kernel(mk, idx=idx, axis_names=axis_names)
        if kernel.name in seen:
            raise InvalidRhsSpecError(detail=f"duplicate kernel name: {kernel.name!r}")
        seen.add(kernel.name)
        entry = {"name": kernel.name, "kind": kernel.kind, "form": kernel.form}
        optional = {"axes": kernel.axes, "params": kernel.params, "value": kernel.value}
        out.append(entry | {k: v for k, v in optional.items() if v is not None})

    return out


# ---------------------------------------------------------------------------
# Operator normalization
# ---------------------------------------------------------------------------


def _expand_states(
    names: tuple[str, ...],
    *,
    where: str,
    axes: list[dict[str, Any]] | None,
    states: Collection[str],
) -> list[str]:
    """Expand the states that an operator acts on.

    Returns:
        Names of all cells of each state.

    Raises:
        InvalidRhsSpecError: If a name is not a declared state, or selects only some
            of its cells. An engine applies an operator to complete states.
    """
    lookup = build_axis_lookup(axes or [])
    declared: dict[str, list[str]] = {}
    for state in states:
        declared.setdefault(parse_selector(state)[0], []).append(state)
    own = {
        state: [cell for cell, _ in expand_selector(state, axis_lookup=lookup)]
        for state in states
    }
    result: dict[str, None] = {}
    for index, name in enumerate(names):
        place = f"{where}[{index}]"
        base, tokens = parse_selector(name)
        templates = declared.get(base, [])
        same = [s for s in templates if set(parse_selector(s)[1]) == set(tokens)]
        if same or not tokens:
            # A bare name without a state of exactly this form means all its parts.
            selected = [cell for state in same or templates for cell in own[state]]
        else:
            # Such as ``S[x]`` for the written-out states ``S__x_i`` and ``S__x_j``.
            wanted = expand_selector(name, axis_lookup=lookup, context=place)
            selected = [cell for cell, _ in wanted]
            chosen = set(selected)
            touched = [cells for cells in own.values() if not chosen.isdisjoint(cells)]
            if chosen != {cell for cells in touched for cell in cells}:
                selected = []
        if not selected:
            detail = f"{place}={name!r} not in state"
            if templates:
                forms = " or ".join(repr(s) for s in dict.fromkeys([base, *templates]))
                detail = f"{place}={name!r} must be {forms}"
            raise InvalidRhsSpecError(detail=detail)
        result.update(dict.fromkeys(selected))
    return list(result)


def _check_transfer(
    transfer: KernelTransfer, *, where: str, axes: list[dict[str, Any]] | None
) -> None:
    """Check the axis and coordinates of a kernel's transfer.

    Raises:
        InvalidRhsSpecError: If one of them is not declared.
    """
    coords = {
        str(ax.get("name")): [str(c) for c in (ax.get("coords") or [])]
        for ax in axes or []
    }
    if coords and transfer.axis not in coords:
        raise InvalidRhsSpecError(
            detail=f"{where}.axis {transfer.axis!r} is not defined"
        )
    allowed = coords.get(transfer.axis)
    for side, value in (("source", transfer.source), ("target", transfer.target)):
        if allowed and value not in allowed:
            raise InvalidRhsSpecError(
                detail=(
                    f"{where}.{side} {value!r} is not a coordinate of {transfer.axis!r}"
                )
            )


def _normalize_single_operator(
    raw: object,
    idx: int,
    *,
    axis_names: set[str],
    states: Collection[str],
    axes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply the operator models and check the names from other blocks.

    Returns:
        The entry with normalized fields. Keys that its kind does not read stay.

    Raises:
        InvalidRhsSpecError: If a field is invalid or a name is not declared.
    """
    where = f"operators[{idx}]"
    entry = _ensure_mapping(raw, name=where)
    try:
        operator = OPERATOR.validate_python(known_operator_fields(entry))
    except ValidationError as exc:
        missing: dict[tuple[str, ...], str] = {
            ("axis",): "must be a non-empty string",
            ("kind",): "must be a non-empty string (e.g., advection/jump_integral)",
            ("kernel",): "must be a mapping",
            ("kernel", "params"): "must be a mapping",
        }
        detail = error_text(exc, where=where, missing=missing)
        raise InvalidRhsSpecError(detail=detail) from exc
    if operator.axis not in axis_names:
        raise InvalidRhsSpecError(
            detail=f"{where} references unknown axis {operator.axis!r}"
        )

    out = write_operator(entry, operator)
    if operator.apply_to is not None:
        out["apply_to"] = _expand_states(
            operator.apply_to, where=f"{where}.apply_to", axes=axes, states=states
        )
    if isinstance(operator, JumpIntegralOperator):
        types = {ax.get("name"): ax.get("type") for ax in axes or ()}
        if (
            types.get(operator.axis) in {None, "categorical"}
            and operator.direction != "both"
        ):
            raise InvalidRhsSpecError(
                detail=f"{where}.direction must be 'both' for a categorical axis"
            )
    elif isinstance(operator, AxisKernelOperator) and operator.kernel.transfer:
        _check_transfer(
            operator.kernel.transfer, where=f"{where}.kernel.transfer", axes=axes
        )
    return out


def _normalize_operators(
    raw_ops: object,
    *,
    axis_names: set[str],
    states: Collection[str],
    axes: list[dict[str, Any]] | None = None,
) -> object:
    """Normalize operator metadata and validate axis references.

    Returns:
        List of normalized operator definitions, or ``raw_ops`` itself if it is a
        mapping, which is reserved for other metadata.

    Raises:
        InvalidRhsSpecError: If validation fails.
    """
    if raw_ops is None or isinstance(raw_ops, _MappingABC):
        return raw_ops
    if not isinstance(raw_ops, (list, tuple)):
        raise InvalidRhsSpecError(detail="operators must be a list")

    return [
        _normalize_single_operator(
            op, idx, axis_names=axis_names, states=states, axes=axes
        )
        for idx, op in enumerate(raw_ops)
    ]


# ---------------------------------------------------------------------------
# Equation expansion (apply_along / gather)
# ---------------------------------------------------------------------------


def _select_apply_along_kernel(
    bindings: list[tuple[str, str, list[str] | None]],
    kernel_form: str | None,
    *,
    axes: list[dict[str, Any]],
) -> str:
    """Select the per-axis helper form for an ``apply_along`` call.

    Returns:
        Either ``"sum"`` or ``"integrate"``.

    Raises:
        InvalidRhsSpecError: If an explicit kernel is incompatible with
            the bound axis types, or if the kernel cannot be inferred from
            mixed/unknown axis types.
    """
    axis_types: dict[str, str] = {
        str(ax.get("name")): str(ax.get("type", "")) for ax in axes
    }
    types = {axis_types.get(ax) for ax, _, _ in bindings}
    sum_compatible = {"categorical", "ordinal"}
    if kernel_form == "sum":
        bad = [ax for ax, _, _ in bindings if axis_types.get(ax) not in sum_compatible]
        if bad:
            raise InvalidRhsSpecError(
                detail=(
                    f"apply_along(kernel=sum) requires categorical or ordinal axes; "
                    f"got incompatible: {bad}"
                )
            )
        return "sum"
    if kernel_form == "integrate":
        bad = [ax for ax, _, _ in bindings if axis_types.get(ax) != "continuous"]
        if bad:
            raise InvalidRhsSpecError(
                detail=(
                    f"apply_along(kernel=integrate) requires continuous axes; "
                    f"got non-continuous: {bad}"
                )
            )
        return "integrate"
    if types and types.issubset(sum_compatible):
        return "sum"
    if types == {"continuous"}:
        return "integrate"
    raise InvalidRhsSpecError(
        detail=(
            "apply_along(...) cannot infer kernel for mixed/unknown axis types "
            f"({sorted(t for t in types if t)}); pass kernel=sum or kernel=integrate"
        )
    )


def _build_apply_along_axis_options(
    ax_name: str,
    filt: list[str] | None,
    *,
    kernel: str,
    axis: dict[str, Any],
) -> list[tuple[str, float]]:
    """Build the per-axis ``(coord, weight)`` list for one apply_along binding.

    Filter semantics depend on axis type:

    - **Categorical**: ``filt`` is the explicit list of coord names to retain.
      Unknown coords are rejected.
    - **Ordinal**: ``filt`` must be exactly ``[lo_label, hi_label]`` -- two
      coord names interpreted as the inclusive index range from
      ``index(lo_label)`` to ``index(hi_label)`` along the declared axis
      order.  All coords in that contiguous slice are retained with weight 1.
    - **Continuous**: ``filt`` is interpreted as the closed sub-interval
      endpoints ``[lo, hi]`` (must be exactly two numeric values).  All axis
      coords ``c`` with ``lo <= c <= hi`` are retained, and trapezoidal
      weights are recomputed for that sub-interval.

    Args:
        ax_name: Name of the bound axis.
        filt: Optional ``in [...]`` filter; ``None`` for full axis.
        kernel: ``"sum"`` or ``"integrate"``.
        axis: The axis dict from the normalized spec.

    Returns:
        List of ``(coord_str, weight)`` pairs to be combined under ``product``.

    Raises:
        InvalidRhsSpecError: If the axis has no coords; if a categorical
            filter lists an unknown coord; if an ordinal filter is not a
            2-element ``[lo_label, hi_label]`` pair, names an unknown coord,
            or has ``index(lo) > index(hi)``; if a continuous-axis filter is
            not a 2-element ``[lo, hi]`` pair, has ``lo > hi``, or selects no
            axis coords; or if a continuous axis is missing trapezoidal
            ``deltas``.
    """
    coords = [str(c) for c in axis.get("coords", [])]
    if not coords:
        raise InvalidRhsSpecError(detail=f"apply_along axis {ax_name!r} has no coords")
    ax_type = str(axis.get("type", ""))
    is_continuous = ax_type == "continuous"
    is_ordinal = ax_type == "ordinal"
    if kernel != "integrate":
        if filt is None:
            return [(c, 1.0) for c in coords]
        if is_continuous:
            sub_coords = _continuous_subinterval_coords(ax_name, coords, filt)
            return [(c, 1.0) for c in sub_coords]
        if is_ordinal:
            sub_coords = _ordinal_subrange_coords(ax_name, coords, filt)
            return [(c, 1.0) for c in sub_coords]
        unknown = [c for c in filt if c not in coords]
        if unknown:
            raise InvalidRhsSpecError(
                detail=(
                    f"apply_along axis {ax_name!r} filter has unknown coords: {unknown}"
                )
            )
        return [(c, 1.0) for c in filt]
    deltas = axis.get("deltas") or []
    if len(deltas) != len(coords):
        raise InvalidRhsSpecError(
            detail=f"apply_along axis {ax_name!r} missing or mismatched deltas"
        )
    if filt is None:
        return [(c, float(d)) for c, d in zip(coords, deltas, strict=True)]
    sub_coords = _continuous_subinterval_coords(ax_name, coords, filt)
    sub_floats = [float(c) for c in sub_coords]
    sub_deltas = _compute_axis_deltas(sub_floats, idx=0)
    return list(zip(sub_coords, sub_deltas, strict=True))


def _continuous_subinterval_coords(
    ax_name: str, coords: list[str], filt: list[str]
) -> list[str]:
    """Resolve a continuous-axis ``in [lo, hi]`` filter to retained coord strings.

    Args:
        ax_name: Name of the bound axis (used in error messages).
        coords: All axis coords as strings, in axis order.
        filt: Filter list parsed from the spec; must contain exactly two
            numeric values ``[lo, hi]`` with ``lo <= hi``.

    Returns:
        List of coord strings (in axis order) for which ``lo <= c <= hi``.

    Raises:
        InvalidRhsSpecError: If ``filt`` is not a 2-element list, the
            endpoints are not numeric, ``lo > hi``, or no axis coord falls in
            the closed interval ``[lo, hi]``.
    """
    if len(filt) != 2:
        raise InvalidRhsSpecError(
            detail=(
                f"apply_along axis {ax_name!r} continuous filter must be a "
                f"2-element [lo, hi] interval (got {len(filt)} entries)"
            )
        )
    try:
        lo = float(filt[0])
        hi = float(filt[1])
    except ValueError as exc:
        raise InvalidRhsSpecError(
            detail=(
                f"apply_along axis {ax_name!r} continuous filter endpoints must "
                f"be numeric (got {filt!r})"
            )
        ) from exc
    if lo > hi:
        raise InvalidRhsSpecError(
            detail=(
                f"apply_along axis {ax_name!r} continuous filter endpoints must "
                f"satisfy lo <= hi (got [{lo}, {hi}])"
            )
        )
    sub = [c for c in coords if lo <= float(c) <= hi]
    if not sub:
        raise InvalidRhsSpecError(
            detail=(
                f"apply_along axis {ax_name!r} continuous filter [{lo}, {hi}] "
                "selects no axis coords"
            )
        )
    return sub


def _ordinal_subrange_coords(
    ax_name: str, coords: list[str], filt: list[str]
) -> list[str]:
    """Resolve an ordinal-axis ``in [lo_label, hi_label]`` filter to retained coords.

    The two filter entries must be coord labels declared on the axis.  The
    inclusive index range from ``index(lo_label)`` to ``index(hi_label)``
    along the declared axis order is returned.

    Args:
        ax_name: Name of the bound axis (used in error messages).
        coords: All axis coords as strings, in declared axis order.
        filt: Filter list parsed from the spec; must contain exactly two
            coord labels ``[lo_label, hi_label]`` with
            ``index(lo_label) <= index(hi_label)``.

    Returns:
        List of coord strings (in axis order) for the inclusive index range.

    Raises:
        InvalidRhsSpecError: If ``filt`` is not a 2-element list, an endpoint
            is not a declared coord label, or ``index(lo) > index(hi)``.
    """
    if len(filt) != 2:
        raise InvalidRhsSpecError(
            detail=(
                f"apply_along axis {ax_name!r} ordinal filter must be a "
                f"2-element [lo_label, hi_label] range (got {len(filt)} entries)"
            )
        )
    lo_label, hi_label = filt[0], filt[1]
    unknown = [c for c in (lo_label, hi_label) if c not in coords]
    if unknown:
        raise InvalidRhsSpecError(
            detail=(
                f"apply_along axis {ax_name!r} ordinal filter has unknown "
                f"coords: {unknown}"
            )
        )
    lo_idx = coords.index(lo_label)
    hi_idx = coords.index(hi_label)
    if lo_idx > hi_idx:
        raise InvalidRhsSpecError(
            detail=(
                f"apply_along axis {ax_name!r} ordinal filter endpoints must "
                f"satisfy index(lo) <= index(hi) (got [{lo_label!r}, {hi_label!r}] "
                f"at indices [{lo_idx}, {hi_idx}])"
            )
        )
    return coords[lo_idx : hi_idx + 1]
