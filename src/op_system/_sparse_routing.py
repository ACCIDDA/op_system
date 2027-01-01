"""Lower explicitly declared static routing supports to edge-value parameters.

The bounded contract accepts a single linear matrix factor and coefficients
independent of the routed axis. Dense routing remains the default. No runtime
zeros are inspected and no matrix values are clipped or silently discarded.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, NamedTuple

from ._axes import _normalize_axes
from ._errors import InvalidRhsSpecError, UnsupportedFeatureError
from ._ir import (
    Apply,
    AxisIndex,
    Expr,
    Subscript,
    Sym,
    parse_expr_to_ir,
    unparse_ir,
    walk,
)
from ._normalize_ir import _resolve_time_axis_name
from ._reduced_axes import bind_reduced_axes, transition_axes
from ._templates import PinnedToken, WildcardToken, parse_selector


class _StaticRouting(NamedTuple):
    axis: str
    edge_axis: str
    support: tuple[tuple[str, str], ...]


def _read_support(value: object, axes: Mapping[str, list[str]]) -> _StaticRouting:
    """Read a nonempty, fixed ordered support, never runtime parameter values.

    Returns:
        Validated immutable declaration.

    Raises:
        InvalidRhsSpecError: A declaration, coordinate or edge axis is invalid.
    """
    if not isinstance(value, Mapping) or set(value) != {
        "indices",
        "edge_axis",
        "support",
    }:
        raise InvalidRhsSpecError(
            detail="sparse_routing needs indices, edge_axis and support"
        )
    indices, edge_axis, support = value["indices"], value["edge_axis"], value["support"]
    if (
        not isinstance(indices, (list, tuple))
        or len(indices) != 2
        or not all(isinstance(axis, str) for axis in indices)
        or indices[0] != indices[1]
        or indices[0] not in axes
    ):
        raise InvalidRhsSpecError(
            detail="sparse_routing needs a repeated discrete axis and edge_axis"
        )
    if not isinstance(edge_axis, str) or not edge_axis.isidentifier():
        raise InvalidRhsSpecError(detail="sparse_routing needs an edge-axis identifier")
    if not isinstance(support, (list, tuple)) or not support:
        raise InvalidRhsSpecError(
            detail="sparse_routing edge mode requires nonempty static support"
        )
    pairs = []
    for pair in support:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(
                not isinstance(coord, str) or coord not in axes[indices[0]]
                for coord in pair
            )
        ):
            raise InvalidRhsSpecError(
                detail="sparse_routing pairs must contain declared coordinates"
            )
        pairs.append((pair[0], pair[1]))
    if len(set(pairs)) != len(pairs):
        raise InvalidRhsSpecError(
            detail="sparse_routing support contains duplicate pairs"
        )
    if edge_axis == indices[0]:
        raise InvalidRhsSpecError(
            detail="sparse_routing edge axis must differ from its routed axis"
        )
    return _StaticRouting(indices[0], edge_axis, tuple(pairs))


def _references(expr: Expr, names: set[str]) -> set[str]:
    return {
        node.name
        for node in walk(expr)
        if isinstance(node, (Subscript, Sym)) and node.name in names
    }


def _factors(expr: Expr) -> tuple[Expr, ...]:
    if isinstance(expr, Apply) and expr.op == "*":
        return tuple(factor for arg in expr.args for factor in _factors(arg))
    return (expr,)


def _pin_selector(text: str, axis: str, alias: str, coordinate: str) -> str:
    base, tokens = parse_selector(text)
    parts = []
    for token in tokens:
        if isinstance(token, WildcardToken):
            parts.append(
                f"{axis}={coordinate}"
                if token.axis == f"{axis}:{alias}"
                else token.axis
            )
        elif isinstance(token, PinnedToken):
            parts.append(f"{token.axis}={token.coord}")
    return base + "[" + ",".join(parts) + "]"


def _lower_transition(
    transition: Mapping[str, Any],
    index: int,
    parameter: str,
    declaration: _StaticRouting,
    axes: Mapping[str, list[str]],
) -> list[dict[str, Any]]:
    """Use the existing routing validator, then lower only its declared edges.

    Returns:
        Coordinate-pinned transitions with one ordered edge-value coordinate each.

    Raises:
        UnsupportedFeatureError: The rate is outside the bounded linear contract.
    """
    # Called after _normalize has loaded; reuse its routing safety checks rather
    # than maintaining a second selector/alias contract.
    from ._normalize import _routing_parts  # ruff: ignore[import-outside-top-level]

    _, from_tokens = parse_selector(transition.get("from", ""))
    _, to_tokens = parse_selector(transition.get("to", ""))
    expression = bind_reduced_axes(
        parse_expr_to_ir(transition["rate"], lower_helpers=True),
        result_axes=transition_axes(from_tokens, to_tokens, transition.get("name")),
        cell_axes=axes,
        axis_coords=axes,
    )
    routing = _routing_parts(
        frm_tokens=from_tokens,
        to_tokens=to_tokens,
        source_only="from" not in transition,
        ir_rate_raw=expression,
        axis_lookup=axes,
        where=f"transitions[{index}]",
    )
    factors = _factors(expression)
    matrix = tuple(
        f for f in factors if isinstance(f, Subscript) and f.name == parameter
    )
    if (
        routing is None
        or routing.source_alias is None
        or routing.axis != declaration.axis
        or len(matrix) != 1
        or len(_references(expression, {parameter})) != 1
    ):
        raise UnsupportedFeatureError(
            feature="static sparse routing",
            detail="requires one linear matrix factor and source/target aliases",
        )
    selected = matrix[0]
    expected = (
        AxisIndex(declaration.axis, routing.source_alias),
        AxisIndex(declaration.axis, routing.target_alias),
    )
    if len(selected.indices) < 2 or selected.indices[-2:] != expected:
        raise UnsupportedFeatureError(
            feature="static sparse routing",
            detail="matrix indices must end in source then target aliases",
        )
    for factor in factors:
        if factor is selected:
            continue
        if _references(factor, {parameter}) or any(
            (
                isinstance(node, Subscript)
                and any(i.axis == declaration.axis for i in node.indices)
            )
            or (
                isinstance(node, Sym)
                and node.name
                in {declaration.axis, routing.source_alias, routing.target_alias}
            )
            for node in walk(factor)
        ):
            raise UnsupportedFeatureError(
                feature="static sparse routing",
                detail="coefficient must be independent of the routed axis and matrix",
            )
    lowered = []
    for edge, (source, target) in enumerate(declaration.support):
        edge_matrix = Subscript(
            parameter,
            (*selected.indices[:-2], AxisIndex(declaration.edge_axis, f"e{edge}")),
        )
        rate = (
            unparse_ir(
                Apply("*", tuple(edge_matrix if f is selected else f for f in factors))
            )
            if len(factors) > 1
            else unparse_ir(edge_matrix)
        )
        item = {
            **transition,
            "from": _pin_selector(
                transition["from"], declaration.axis, routing.source_alias, source
            ),
            "to": _pin_selector(
                transition["to"], declaration.axis, routing.target_alias, target
            ),
            "rate": rate,
        }
        if "name" in item:
            item["name"] = f"{item['name']}__edge_{edge}"
        lowered.append(item)
    return lowered


def _install_edge_axes(
    axes: list[dict[str, Any]],
    lookup: Mapping[str, list[str]],
    declarations: Mapping[str, _StaticRouting],
) -> set[str]:
    """Install owned parameter-only edge axes in declaration order.

    Returns:
        Names of edge axes, for state-axis exclusion.

    Raises:
        InvalidRhsSpecError: Edge axes conflict or have incompatible labels.
    """
    edge_axes = set()
    for declaration in declarations.values():
        if declaration.edge_axis in edge_axes:
            raise InvalidRhsSpecError(
                detail="sparse_routing edge axes must be unique per parameter"
            )
        edge_axes.add(declaration.edge_axis)
        labels = [f"e{i}" for i in range(len(declaration.support))]
        if declaration.edge_axis in lookup:
            if lookup[declaration.edge_axis] != labels:
                raise InvalidRhsSpecError(
                    detail="declared edge-axis coordinates disagree with support order"
                )
        else:
            axes.append({
                "name": declaration.edge_axis,
                "type": "categorical",
                "coords": labels,
                "size": len(labels),
            })
    return edge_axes


def _reject_other_matrix_uses(spec: Mapping[str, Any], names: set[str]) -> None:
    """Reject matrix meaning changes outside explicitly lowered transitions.

    Raises:
        UnsupportedFeatureError: A declared matrix is used by an alias or output.
    """

    def contains_reference(value: object) -> bool:
        if isinstance(value, Mapping):
            return any(contains_reference(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(contains_reference(item) for item in value)
        if isinstance(value, str):
            # These blocks contain selectors as well as expressions. Token
            # identities conservatively reject reuse without parsing selectors.
            return bool(set(re.findall(r"[A-Za-z_]\w*", value)) & names)
        return False

    for block in ("aliases", "observables", "initial_state", "operators", "kernels"):
        meta = spec.get("meta")
        nested = meta.get(block) if isinstance(meta, Mapping) else None
        if contains_reference(spec.get(block)) or contains_reference(nested):
            raise UnsupportedFeatureError(
                feature="static sparse routing",
                detail=f"edge matrices cannot also be referenced by {block}",
            )


def _lower_sparse_routing(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    """Prepare an explicitly requested edge representation before normal scanning.

    Returns:
        Owned spec with parameter-only edge axes and retained structural support.

    Raises:
        InvalidRhsSpecError: Support declarations or usages are missing/ambiguous.
        UnsupportedFeatureError: Matrix references occur outside supported routes.
    """
    raw = spec.get("sparse_routing")
    if raw is None:
        return spec
    if not isinstance(raw, Mapping) or any(
        not isinstance(name, str) or not name.isidentifier() for name in raw
    ):
        raise InvalidRhsSpecError(
            detail="sparse_routing must map parameters to static support declarations"
        )
    axes = _normalize_axes(
        spec.get("axes"), time_axis_name=_resolve_time_axis_name(spec)
    )
    lookup = {axis["name"]: list(axis["coords"]) for axis in axes}
    discrete = {
        axis["name"]: list(axis["coords"])
        for axis in axes
        if axis["type"] in {"categorical", "ordinal"}
    }
    declarations = {name: _read_support(value, discrete) for name, value in raw.items()}
    edge_axes = _install_edge_axes(axes, lookup, declarations)
    for state in spec.get("state", ()):
        if any(token.axis in edge_axes for token in parse_selector(state)[1]):
            raise InvalidRhsSpecError(
                detail="sparse_routing edge axes are parameter-only, not state axes"
            )
    names = set(declarations)
    _reject_other_matrix_uses(spec, names)
    transitions, used = [], set()
    for index, transition in enumerate(spec.get("transitions", ())):
        if not isinstance(transition, Mapping) or not isinstance(
            transition.get("rate"), str
        ):
            raise InvalidRhsSpecError(
                detail="sparse_routing requires transition mappings with string rates"
            )
        references = _references(parse_expr_to_ir(transition["rate"]), names)
        if not references:
            transitions.append(dict(transition))
            continue
        if len(references) != 1:
            raise UnsupportedFeatureError(
                feature="static sparse routing",
                detail="one supported matrix is allowed per transition",
            )
        parameter = next(iter(references))
        used.add(parameter)
        transitions.extend(
            _lower_transition(
                transition, index, parameter, declarations[parameter], lookup
            )
        )
    if used != names:
        raise InvalidRhsSpecError(
            detail="each sparse_routing declaration needs a supported transition use"
        )
    retained = {
        name: {
            "indices": (value.axis, value.axis),
            "edge_axis": value.edge_axis,
            "support": value.support,
        }
        for name, value in declarations.items()
    }
    return {
        **spec,
        "axes": axes,
        "transitions": transitions,
        "sparse_routing": retained,
    }
