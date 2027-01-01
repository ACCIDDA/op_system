"""Bounded declared-flow expansion using typed selectors and expression indices."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, NoReturn

from ._errors import InvalidRhsSpecError, UnsupportedFeatureError
from ._ir import (
    AxisIndex,
    Expr,
    Reduce,
    Subscript,
    _map_children,
    parse_expr_to_ir,
    unparse_ir,
)
from ._ir_templates import _free_axes_in
from ._reduced_axes import bind_reduced_axes, transition_axes
from ._templates import PinnedToken, parse_selector

if TYPE_CHECKING:
    from .specs import TransitionsRhs


def _invalid() -> NoReturn:
    raise InvalidRhsSpecError(detail="Inconsistent compact diagram metadata")


def _cells(rhs: TransitionsRhs, selector: object) -> list[tuple[str, dict[str, str]]]:
    if not isinstance(selector, str):
        _invalid()
    base, tokens = parse_selector(str(selector))
    axes = {token.axis.split(":", 1)[0] for token in tokens}
    result = []
    for template in rhs.state_templates:
        if template.base != base or set(template.axes) != axes:
            continue
        if len(template.expanded_names) != len(template.coord_assignments):
            _invalid()
        for name, coordinates in zip(
            template.expanded_names, template.coord_assignments, strict=True
        ):
            if all(
                not isinstance(token, PinnedToken)
                or coordinates.get(token.axis) == token.coord
                for token in tokens
            ):
                result.append((name, dict(coordinates)))
    if not result:
        _invalid()
    return result


def _pin(expr: Expr, values: Mapping[tuple[str, str | None], str]) -> Expr:
    if isinstance(expr, Subscript):
        return Subscript(
            expr.name,
            tuple(
                AxisIndex(
                    index.axis,
                    values.get((index.axis, index.coord), index.coord),
                    index.kind,
                )
                for index in expr.indices
            ),
        )
    if isinstance(expr, Reduce):
        bound = {alias for _, alias in expr.bindings}
        active = {key: value for key, value in values.items() if key[1] not in bound}
        return Reduce(
            expr.kind, expr.bindings, _pin(expr.body, active), expr.filters, expr.kernel
        )
    return _map_children(expr, lambda child: _pin(child, values))


def _record(
    entry: Mapping[str, object],
    source: str,
    target: str | None,
    values: Mapping[tuple[str, str | None], str],
) -> dict[str, object]:
    rate = entry.get("rate")
    if not isinstance(rate, str) or not rate.strip():
        _invalid()
    return {
        "from": source,
        "to": target,
        "rate": unparse_ir(
            _pin(parse_expr_to_ir(str(rate), lower_helpers=True), values)
        ),
        "name": entry.get("name"),
        "external_loss": target is None,
    }


def _check_size(count: int, remaining: int) -> None:
    """Refuse a candidate expansion before allocating its individual edges.

    Raises:
        ValueError: Expansion exceeds the remaining edge budget.
    """
    if count > remaining:
        msg = "Transition diagram expanded size limit exceeded"
        raise ValueError(msg)


def _routing(  # ruff: ignore[too-many-locals]
    rhs: TransitionsRhs,
    entry: Mapping[str, object],
    routing: Mapping[str, object],
    remaining: int,
) -> list[dict[str, object]]:
    sources = _cells(rhs, entry.get("from"))
    axis, source_alias, target_alias = (
        routing.get(key) for key in ("axis", "source_alias", "target_alias")
    )
    if (
        not isinstance(axis, str)
        or not isinstance(target_alias, str)
        or (source_alias is not None and not isinstance(source_alias, str))
    ):
        _invalid()
    rate = entry.get("rate")
    if not isinstance(rate, str):
        _invalid()
    _, source_tokens = parse_selector(str(entry.get("from")))
    _, target_tokens = parse_selector(str(entry.get("to")))
    bound_rate = bind_reduced_axes(
        parse_expr_to_ir(rate, lower_helpers=True),
        result_axes=transition_axes(source_tokens, target_tokens, entry.get("name")),
    )
    if axis in _free_axes_in(bound_rate, shaped={}, memo={}):
        msg = (
            "Bare routed-axis rates lack a common flow contract; "
            "use explicit source/target aliases"
        )
        raise UnsupportedFeatureError(feature="transition_diagram", detail=msg)
    source_routed = [
        token.axis.split(":", 1) for token in source_tokens if ":" in token.axis
    ]
    target_routed = [
        token.axis.split(":", 1) for token in target_tokens if ":" in token.axis
    ]
    if (
        target_routed != [[axis, target_alias]]
        or source_routed != ([] if source_alias is None else [[axis, source_alias]])
        or routing.get("target_only") is not (source_alias is None)
    ):
        _invalid()
    source_pins = {
        token.axis for token in source_tokens if isinstance(token, PinnedToken)
    }
    target_pins = {
        token.axis for token in target_tokens if isinstance(token, PinnedToken)
    }
    if source_pins != target_pins:
        msg = "Mixed pinned/wildcard routing slabs lack a conservative edge contract"
        raise UnsupportedFeatureError(feature="transition_diagram", detail=msg)
    matching_axes = {
        token.axis for token in source_tokens if ":" not in token.axis
    } - source_pins
    targets = _cells(rhs, entry.get("to"))
    groups: dict[tuple[tuple[str, str], ...], list[tuple[str, dict[str, str]]]] = {}
    for target, coordinates in targets:
        key = tuple(
            sorted(
                (name, value)
                for name, value in coordinates.items()
                if name in matching_axes
            )
        )
        groups.setdefault(key, []).append((target, coordinates))
    matches = [
        (
            source,
            coordinates,
            groups.get(
                tuple(
                    sorted(
                        (name, value)
                        for name, value in coordinates.items()
                        if name in matching_axes
                    )
                ),
                [],
            ),
        )
        for source, coordinates in sources
    ]
    count = sum(len(group) for _, _, group in matches)
    _check_size(count, remaining)
    result = []
    for source, source_coordinates, group in matches:
        for target, target_coordinates in group:
            values: dict[tuple[str, str | None], str] = {
                (name, None): value
                for name, value in source_coordinates.items()
                if name != axis
            }
            if source_alias is not None:
                values[str(axis), str(source_alias)] = source_coordinates[str(axis)]
            values[str(axis), str(target_alias)] = target_coordinates[str(axis)]
            result.append(_record(entry, source, target, values))
    return result


def _shift(
    rhs: TransitionsRhs,
    entry: Mapping[str, object],
    shift: Mapping[str, object],
    remaining: int,
) -> list[dict[str, object]]:
    sources = _cells(rhs, entry.get("from"))
    axis, step, boundary = (shift.get(key) for key in ("axis", "step", "boundary"))
    if (
        not isinstance(axis, str)
        or type(step) is not int
        or boundary not in {"stay", "absorb"}
    ):
        _invalid()
    if entry.get("from") != entry.get("to") or step == 0:
        _invalid()
    coordinates = next(
        (
            tuple(str(value) for value in item["coords"])
            for item in rhs.meta.get("axes", ())
            if item["name"] == axis
        ),
        (),
    )
    if abs(step) >= len(coordinates):
        _invalid()
    destinations = {tuple(sorted(values.items())): name for name, values in sources}
    planned: list[tuple[str, str | None, dict[tuple[str, str | None], str]]] = []
    for source, values in sources:
        if axis not in values or values[axis] not in coordinates:
            _invalid()
        index = coordinates.index(values[axis]) + int(step)
        target_values = dict(values)
        if 0 <= index < len(coordinates):
            target_values[str(axis)] = coordinates[index]
            target = destinations.get(tuple(sorted(target_values.items())))
            if target is None:
                _invalid()
        elif boundary == "stay":
            continue
        else:
            target = None
        planned.append((
            source,
            target,
            {(name, None): value for name, value in values.items()},
        ))
    _check_size(len(planned), remaining)
    return [
        _record(entry, source, target, values) for source, target, values in planned
    ]


def expand_compact(
    rhs: TransitionsRhs, entry: Mapping[str, object], remaining: int
) -> list[dict[str, object]]:
    """Expand a compact declaration only after counting its candidate edges.

    Returns:
        Explicit declared edges, including absorbing losses.

    """
    routing, shift = entry.get("routing"), entry.get("coord_shift")
    if isinstance(routing, Mapping) and shift is None:
        return _routing(rhs, entry, routing, remaining)
    if isinstance(shift, Mapping) and routing is None:
        return _shift(rhs, entry, shift, remaining)
    _invalid()
