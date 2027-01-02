"""IR-side expansion of ``Reduce`` nodes into pointwise IR.

This module mirrors the string-level :func:`_normalize._expand_apply_along`
pipeline but operates on typed IR. After running
:func:`expand_reduce_pointwise` on an expression every ``Reduce`` node
(``apply_along``, ``sum_over``, ``integrate_over``) is folded into an
explicit ``Apply("+", ...)`` chain of per-coord pointwise terms, where
each :class:`Subscript` reference whose bound positions are resolved has
its name mangled (e.g. ``I__pop_p1``) or — for multi-axis shaped
parameters whose every position is resolved — is rewritten as a
literal-integer subscript (e.g. ``K[2, 0]``).

The pass is bottom-up: nested ``Reduce`` nodes are expanded first, so
the surrounding pass only ever sees already-pointwise children.
"""

from __future__ import annotations

import contextlib
from itertools import product
from typing import TYPE_CHECKING, Any

from op_system._ir import (
    Apply,
    AxisIndex,
    AxisKind,
    Expr,
    Literal,
    Reduce,
    Subscript,
    Sym,
    _map_children,
    walk,
)
from op_system._sum_values import coordinate_array_axis
from op_system._templates import _sanitize_fragment

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence


def expand_reduce_pointwise(  # ruff: ignore[too-many-arguments]
    expr: Expr,
    *,
    axes: Sequence[Mapping[str, Any]],
    shaped_params: Mapping[str, tuple[str, ...]] | None = None,
    lhs_assignment: Mapping[str, str] | None = None,
    open_axes: Collection[str] = (),
    axis_coords: Mapping[str, Sequence[str]] | None = None,
) -> Expr:
    """Recursively expand ``Reduce`` nodes into pointwise IR.

    Args:
        expr: Root IR expression to expand.
        axes: Normalized axis dicts (each with ``name``, ``type``,
            ``coords``, and optional ``deltas``).
        shaped_params: Mapping from shaped-parameter name to its declared
            axis tuple. Multi-axis entries enable integer-indexed
            rewriting when every position is resolved.
        lhs_assignment: Free-axis assignment from the equation's LHS
            template row (e.g. ``{"age": "a0"}``). Needed for the current cell
            of a reduced axis, such as the first index of ``K[age, age:ap]``
            or ``k[age]`` in ``sum_over(k[age]*I[age:ap], age=ap)``.
        open_axes: Axes of the result whose current cell is filled in later, by
            :func:`op_system._ir_templates.expand_inline_templates`. A bare
            index on one of them stays bare.
        axis_coords: ``{axis_name: [coord, ...]}`` for resolving coord
            names to integer positions on shaped-parameter axes.

    Returns:
        A pointwise IR expression: same shape as ``expr`` but with every
        ``Reduce`` replaced by its expanded weighted-sum form.
    """
    shaped_params = shaped_params or {}
    lhs_assignment = lhs_assignment or {}
    axis_coords = axis_coords or {}

    # Bottom-up: expand children first so the current node only sees
    # already-pointwise sub-expressions.
    expanded = _expand_children(
        expr,
        axes=axes,
        shaped_params=shaped_params,
        lhs_assignment=lhs_assignment,
        open_axes=open_axes,
        axis_coords=axis_coords,
    )
    if isinstance(expanded, Reduce):
        return _expand_one_reduce(
            expanded,
            axes=axes,
            shaped_params=shaped_params,
            lhs_assignment=lhs_assignment,
            open_axes=open_axes,
            axis_coords=axis_coords,
        )
    return expanded


def _expand_children(  # ruff: ignore[too-many-arguments]
    expr: Expr,
    *,
    axes: Sequence[Mapping[str, Any]],
    shaped_params: Mapping[str, tuple[str, ...]],
    lhs_assignment: Mapping[str, str],
    open_axes: Collection[str],
    axis_coords: Mapping[str, Sequence[str]],
) -> Expr:
    """Recurse into ``expr``'s children, expanding ``Reduce`` nodes.

    Returns:
        ``expr`` with every nested ``Reduce`` replaced by its expansion.
    """
    if isinstance(expr, (Literal, Sym, Subscript)):
        return expr
    if isinstance(expr, Apply):
        new_args = tuple(
            expand_reduce_pointwise(
                a,
                axes=axes,
                shaped_params=shaped_params,
                lhs_assignment=lhs_assignment,
                open_axes=open_axes,
                axis_coords=axis_coords,
            )
            for a in expr.args
        )
        if all(n is o for n, o in zip(new_args, expr.args, strict=True)):
            return expr
        return Apply(op=expr.op, args=new_args)
    if isinstance(expr, Reduce):
        new_body = expand_reduce_pointwise(
            expr.body,
            axes=axes,
            shaped_params=shaped_params,
            lhs_assignment=lhs_assignment,
            open_axes=open_axes,
            axis_coords=axis_coords,
        )
        if new_body is expr.body:
            return expr
        return Reduce(
            kind=expr.kind,
            bindings=expr.bindings,
            body=new_body,
            filters=expr.filters,
            kernel=expr.kernel,
        )
    # A sum in the signal or in an option of a history operator.
    return _map_children(
        expr,
        lambda child: expand_reduce_pointwise(
            child,
            axes=axes,
            shaped_params=shaped_params,
            lhs_assignment=lhs_assignment,
            open_axes=open_axes,
            axis_coords=axis_coords,
        ),
    )


def check_reductions(expr: Expr, *, axes: Sequence[Mapping[str, Any]]) -> None:
    """Report the errors of ``expand_reduce_pointwise`` without expanding ``expr``."""
    for node in walk(expr):
        if isinstance(node, Reduce):
            _reduction_terms(node, axes=axes)


def _reduction_terms(
    expr: Reduce, *, axes: Sequence[Mapping[str, Any]]
) -> tuple[str, list[tuple[str, str, list[str] | None]], list[list[tuple[str, float]]]]:
    """Select the coordinates and weights of a ``Reduce`` node.

    Returns:
        The kernel, the bindings ``(axis, variable, filter)``, and the coordinates with
        their weights for each binding.
    """
    # Late import to avoid a hard cycle: _normalize_ir imports _ir_expand
    # for its IR-build path.
    from op_system._normalize_kernels import (  # ruff: ignore[import-outside-top-level]
        _build_apply_along_axis_options,
        _select_apply_along_kernel,
    )

    axis_lookup: dict[str, dict[str, Any]] = {
        str(ax.get("name")): dict(ax) for ax in axes if ax.get("name")
    }
    filters_dict: dict[str, list[str] | None] = {
        ax: list(coords) if coords else None for ax, coords in expr.filters
    }
    bindings: list[tuple[str, str, list[str] | None]] = [
        (ax, var, filters_dict.get(ax)) for ax, var in expr.bindings
    ]

    # Determine the kernel form (sum|integrate|None=auto) from Reduce.kind
    # and explicit Reduce.kernel; mirror the string-side selection.
    kind = expr.kind
    if kind == "sum_over":
        kernel_form: str | None = "sum"
    elif kind == "integrate_over":
        kernel_form = "integrate"
    else:  # "apply_along"
        kernel_form = expr.kernel
    axes_list: list[dict[str, Any]] = [dict(ax) for ax in axes]
    kernel = _select_apply_along_kernel(bindings, kernel_form, axes=axes_list)

    axis_options = [
        _build_apply_along_axis_options(
            ax_name, filt, kernel=kernel, axis=axis_lookup[ax_name]
        )
        for ax_name, _var, filt in bindings
    ]
    return kernel, bindings, axis_options


def _expand_one_reduce(  # ruff: ignore[too-many-arguments]
    expr: Reduce,
    *,
    axes: Sequence[Mapping[str, Any]],
    shaped_params: Mapping[str, tuple[str, ...]],
    lhs_assignment: Mapping[str, str],
    open_axes: Collection[str],
    axis_coords: Mapping[str, Sequence[str]],
) -> Expr:
    """Expand a single ``Reduce`` node into a pointwise weighted-sum IR.

    Returns:
        The pointwise IR replacement for ``expr``.
    """
    axis_order = tuple(str(ax["name"]) for ax in axes if ax.get("name"))
    kernel, bindings, axis_options = _reduction_terms(expr, axes=axes)

    var_to_axis: dict[str, str] = {var: ax for ax, var, _ in bindings}
    terms: list[Expr] = []
    for combo in product(*axis_options):
        var_to_coord: dict[str, str] = {}
        bound: dict[str, str] = {}
        weight = 1.0
        for (ax_name, var_name, _filt), (coord, w) in zip(bindings, combo, strict=True):
            var_to_coord[var_name] = coord
            bound[ax_name] = coord
            weight *= w
        replaced = _substitute_in_body(
            expr.body,
            var_to_coord=var_to_coord,
            var_to_axis=var_to_axis,
            bound=bound,
            axis_order=axis_order,
            shaped_params=shaped_params,
            lhs_assignment=lhs_assignment,
            open_axes=open_axes,
            axis_coords=axis_coords,
        )
        if kernel == "integrate":
            replaced = Apply(op="*", args=(Literal(value=weight), replaced))
        terms.append(replaced)

    if not terms:  # pragma: no cover - guarded by axis_options non-empty
        return Literal(value=0.0)
    if len(terms) == 1:
        return terms[0]
    # Flat N-ary Apply avoids O(N) recursion depth in _unparse_ir / lower.
    return Apply(op="+", args=tuple(terms))


def _substitute_in_body(  # ruff: ignore[too-many-return-statements, too-many-arguments]
    body: Expr,
    *,
    var_to_coord: Mapping[str, str],
    var_to_axis: Mapping[str, str],
    bound: Mapping[str, str],
    axis_order: Sequence[str],
    shaped_params: Mapping[str, tuple[str, ...]],
    lhs_assignment: Mapping[str, str],
    open_axes: Collection[str],
    axis_coords: Mapping[str, Sequence[str]],
) -> Expr:
    """Substitute bound coords into the subscripts of ``body``.

    Inner ``Reduce`` nodes are *not* re-expanded here (the caller handles
    that bottom-up); but their inner body is recursively substituted while
    shadowing any inner binding variable from ``var_to_coord``.

    Returns:
        A new IR expression with substitutions applied.
    """
    if isinstance(body, (Literal, Sym)):
        # A plain name is a parameter or a scalar. The value of a coordinate is a
        # reference to an array (:mod:`op_system._sum_values`).
        return body
    if isinstance(body, Apply):
        new_args = tuple(
            _substitute_in_body(
                a,
                var_to_coord=var_to_coord,
                var_to_axis=var_to_axis,
                bound=bound,
                axis_order=axis_order,
                shaped_params=shaped_params,
                lhs_assignment=lhs_assignment,
                open_axes=open_axes,
                axis_coords=axis_coords,
            )
            for a in body.args
        )
        if all(n is o for n, o in zip(new_args, body.args, strict=True)):
            return body
        return Apply(op=body.op, args=new_args)
    if isinstance(body, Subscript):
        return _rewrite_subscript(
            body,
            var_to_coord=var_to_coord,
            var_to_axis=var_to_axis,
            bound=bound,
            axis_order=axis_order,
            shaped_params=shaped_params,
            lhs_assignment=lhs_assignment,
            open_axes=open_axes,
            axis_coords=axis_coords,
        )
    if isinstance(body, Reduce):
        inner_vars = {var for _, var in body.bindings}
        outer_var_to_coord = {
            k: v for k, v in var_to_coord.items() if k not in inner_vars
        }
        outer_var_to_axis = {
            k: v for k, v in var_to_axis.items() if k not in inner_vars
        }
        new_inner = _substitute_in_body(
            body.body,
            var_to_coord=outer_var_to_coord,
            var_to_axis=outer_var_to_axis,
            bound=bound,
            axis_order=axis_order,
            shaped_params=shaped_params,
            lhs_assignment=lhs_assignment,
            open_axes=open_axes,
            axis_coords=axis_coords,
        )
        if new_inner is body.body:
            return body
        return Reduce(
            kind=body.kind,
            bindings=body.bindings,
            body=new_inner,
            filters=body.filters,
            kernel=body.kernel,
        )
    # The signal and the options of a history operator.
    return _map_children(
        body,
        lambda child: _substitute_in_body(
            child,
            var_to_coord=var_to_coord,
            var_to_axis=var_to_axis,
            bound=bound,
            axis_order=axis_order,
            shaped_params=shaped_params,
            lhs_assignment=lhs_assignment,
            open_axes=open_axes,
            axis_coords=axis_coords,
        ),
    )


def _rewrite_subscript(  # ruff: ignore[too-many-arguments]
    sub: Subscript,
    *,
    var_to_coord: Mapping[str, str],
    var_to_axis: Mapping[str, str],
    bound: Mapping[str, str],
    axis_order: Sequence[str],
    shaped_params: Mapping[str, tuple[str, ...]],
    lhs_assignment: Mapping[str, str],
    open_axes: Collection[str],
    axis_coords: Mapping[str, Sequence[str]],
) -> Expr:
    """IR-level equivalent of :func:`_substitute_apply_along_brackets`.

    For each :class:`AxisIndex` position:

    * ``coord`` indices whose value names a binding variable resolve to
      that binding's current coord (consumed).
    * Bare ``axis`` tokens consume to ``lhs_assignment[axis]``, the current cell,
      and without one to ``bound[axis]``. A reduction that uses the axis name as
      its variable binds the bare token too.
    * Literal ``coord`` indices that happen to equal ``bound[axis]`` are
      consumed; otherwise they remain as-is.

    If every position of a shaped parameter is resolved, the
    result is a literal-integer :class:`Subscript`. For another reference the
    (axis, coord) pairs become a canonical-order ``__axis_<coord>`` suffix.

    Returns:
        The rewritten IR node: a ``Sym`` or a literal-integer ``Subscript`` if all
        positions are resolved, a ``Subscript`` that marks the resolved ones with
        ``AxisKind.COORD`` if some remain, or ``sub`` itself if none is resolved.
    """
    name = sub.name

    indices = tuple(
        _resolve_index(
            idx,
            var_to_coord=var_to_coord,
            var_to_axis=var_to_axis,
            bound=bound,
            lhs_assignment=lhs_assignment,
            open_axes=open_axes,
        )
        for idx in sub.indices
    )
    if indices == sub.indices:
        return sub
    if any(idx.kind is not AxisKind.COORD for idx in indices):
        # ``K[age, age:a0]``: the other indices are resolved later, by position.
        return Subscript(name=name, indices=indices)

    if coordinate_array_axis(name) is not None:
        return Literal(float(indices[0].coord or ""))

    # Shaped parameter → integer-indexed Subscript when every axis
    # matches the param's declared order positionally.
    pairs = [(idx.axis, idx.coord or "") for idx in indices]
    param_axes = shaped_params.get(name, ())
    if param_axes and param_axes == tuple(axis for axis, _ in pairs):
        with contextlib.suppress(KeyError, ValueError):
            positions = [list(axis_coords[axis]).index(c) for axis, c in pairs]
            return Subscript(
                name=name,
                indices=tuple(AxisIndex(axis="", coord=str(p)) for p in positions),
            )

    # Otherwise: fold the pairs into a name suffix. References have the declared
    # order of the axes; only a name that already has a suffix needs sorting.
    base, existing = _split_name_suffix(name, axis_order)
    suffix = _emit_suffix(existing + pairs, axis_order if existing else ())
    return Sym(name=f"{base}{suffix}")


def _resolve_index(  # ruff: ignore[too-many-arguments]
    idx: AxisIndex,
    *,
    var_to_coord: Mapping[str, str],
    var_to_axis: Mapping[str, str],
    bound: Mapping[str, str],
    lhs_assignment: Mapping[str, str],
    open_axes: Collection[str],
) -> AxisIndex:
    """Resolve one index for one term of a sum.

    Returns:
        The index with its coordinate and the kind ``COORD``, or ``idx`` itself if an
        enclosing sum or the current cell resolves it later.
    """
    axis, coord = idx.axis, None
    if idx.kind is AxisKind.COORD:
        return idx
    if idx.coord is not None:
        if idx.coord in var_to_coord:
            coord = var_to_coord[idx.coord]
        elif bound.get(axis) == idx.coord:
            coord = idx.coord
    elif axis in lhs_assignment and axis not in var_to_coord:
        coord = lhs_assignment[axis]
    elif axis in open_axes and axis not in var_to_coord:
        return idx
    elif axis in bound:
        coord = bound[axis]
    elif axis in var_to_axis:
        axis, coord = var_to_axis[axis], var_to_coord[axis]
    return idx if coord is None else AxisIndex(axis, coord, AxisKind.COORD)


def _split_name_suffix(
    name: str, axis_order: Sequence[str]
) -> tuple[str, list[tuple[str, str]]]:
    """Strip trailing ``__<axis>_<coord>`` tokens recognised by ``axis_order``.

    Mirrors :func:`_normalize._substitute_apply_along_brackets._split_suffix`
    so that nested ``apply_along`` expansions converge on the same
    canonical mangled state name regardless of binding order.

    Returns:
        ``(base_name, [(axis, coord), ...])`` where pairs are in left-to-
        right order as they appeared in ``name``.
    """
    ao = tuple(axis_order)
    key = (name, ao)
    cached = _SPLIT_SUFFIX_CACHE.get(key)
    if cached is not None:
        base, pairs = cached
        return base, list(pairs)
    base, pairs_list = _split_name_suffix_impl(name, ao)
    _SPLIT_SUFFIX_CACHE[key] = (base, tuple(pairs_list))
    return base, pairs_list


_SPLIT_SUFFIX_CACHE: dict[
    tuple[str, tuple[str, ...]], tuple[str, tuple[tuple[str, str], ...]]
] = {}


def _split_name_suffix_impl(
    name: str, axis_order: Sequence[str]
) -> tuple[str, list[tuple[str, str]]]:
    if not axis_order:
        return name, []
    parts = name.split("__")
    if len(parts) <= 1:
        return name, []
    suffix_pairs: list[tuple[str, str]] = []
    cut = len(parts)
    for i in range(len(parts) - 1, 0, -1):
        tok = parts[i]
        best: str | None = None
        for ax in axis_order:
            if (
                tok.startswith(f"{ax}_")
                and len(tok) > len(ax) + 1
                and (best is None or len(ax) > len(best))
            ):
                best = ax
        if best is None:
            break
        coord = tok[len(best) + 1 :]
        suffix_pairs.append((best, coord))
        cut = i
    if not suffix_pairs:
        return name, []
    suffix_pairs.reverse()
    base = "__".join(parts[:cut])
    return base, suffix_pairs


def _emit_suffix(pairs: list[tuple[str, str]], axis_order: Sequence[str]) -> str:
    """Render ``pairs`` as ``__axis_<coord>`` tokens in canonical axis order.

    Returns:
        The concatenated suffix string (empty when ``pairs`` is empty).
    """
    ao = tuple(axis_order)
    key = (tuple(pairs), ao)
    cached = _EMIT_SUFFIX_CACHE.get(key)
    if cached is not None:
        return cached
    priority = {ax: i for i, ax in enumerate(ao)}
    if not priority:
        result = "".join(f"__{ax}_{_sanitize_fragment(c)}" for ax, c in pairs)
    else:
        known = sorted(
            (p for p in pairs if p[0] in priority),
            key=lambda p: priority[p[0]],
        )
        unknown = [p for p in pairs if p[0] not in priority]
        result = "".join(f"__{ax}_{_sanitize_fragment(c)}" for ax, c in known + unknown)
    _EMIT_SUFFIX_CACHE[key] = result
    return result


_EMIT_SUFFIX_CACHE: dict[tuple[tuple[tuple[str, str], ...], tuple[str, ...]], str] = {}
