"""op_system._reduced_axes.

Write out which index of a sum is the summed one.

Inside ``sum_over(..., age=a)``, ``I[age:a]`` is the summed cell. A bare ``I[age]`` is
the current cell of the result if the result has the axis ``age``, and the summed cell
if it does not. Only the place where an expression is declared knows the axes of its
result, so that place calls :func:`bind_reduced_axes`. Afterwards a bare axis is always
the current cell, except for a sum that uses the axis name as its variable
(``age=age``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import count
from typing import TYPE_CHECKING

from op_system._ir import (
    Apply,
    AxisIndex,
    Expr,
    HistoryOp,
    Reduce,
    Subscript,
    Sym,
    walk,
)
from op_system._templates import (
    WildcardToken,
    _extract_placeholders_from_expr,
    parse_selector,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence

    from op_system._templates import PinnedToken


def bind_reduced_axes(
    expr: Expr,
    *,
    result_axes: Collection[str],
    cell_axes: Collection[str] = (),
    layouts: Mapping[str, tuple[str, ...]] | None = None,
    axis_coords: Mapping[str, Sequence[str]] | None = None,
) -> Expr:
    """Write bare indices that stand for the summed cell with their variable.

    Args:
        expr: Parsed expression with its sums.
        result_axes: Axes of the result: a bare one is the current cell.
        cell_axes: Axes that have a current cell although the result does not name
            them, such as ``age`` for an equation of the single cell ``S[age=old]``.
            These are the current cell only if the expression needs one: if it also
            reads the bare axis outside the sums over it, or next to the summed index
            of the same axis, as in ``K[age, age:a]``.
        layouts: Declared axes of states and aliases by name. References with another
            order get the declared one, which the names of the cells have too.
        axis_coords: Coordinates of every axis. A variable with the name of an axis or a
            coordinate gets a new name.

    Returns:
        The expression with ``U[i]`` written as ``U[i:v]`` in ``sum_over(U[i], i=v)``
        for a result without the axis ``i``, or ``expr`` itself without such an index.

    Examples:
        >>> from op_system._ir import parse_expr_to_ir, unparse_ir
        >>> ir = parse_expr_to_ir("sum_over(T[s]*U[i], i=v)", lower_helpers=True)
        >>> unparse_ir(bind_reduced_axes(ir, result_axes=["s"]))
        'sum_over(T[s] * U[i:v], i=v)'
    """
    nodes = tuple(walk(expr))
    if not any(isinstance(node, Reduce) for node in nodes):
        return expr
    coords = axis_coords or {}
    avoid = {*coords, *(str(c) for values in coords.values() for c in values)}
    taken = avoid | {n.name for n in nodes if isinstance(n, (Sym, Subscript))}
    for node in nodes:
        if isinstance(node, Reduce):
            taken.update(name for binding in node.bindings for name in binding)
        if isinstance(node, Subscript):
            taken.update(name for i in node.indices for name in (i.axis, i.coord or ""))
    labels = {axis: frozenset(map(str, values)) for axis, values in coords.items()}
    scope = _Scope({}, {}, frozenset(avoid), frozenset(taken), labels)
    needed = set(_cell_axes_needed(expr, scope)) & set(cell_axes)
    context = _Context(frozenset(result_axes) | needed, layouts or {})
    return _bind(expr, scope, context)


@dataclass(frozen=True, slots=True)
class _Context:
    """What the place of declaration knows."""

    free: frozenset[str]
    """Axes with a current cell."""
    layouts: Mapping[str, tuple[str, ...]]
    """Declared axes of states and aliases."""


@dataclass(frozen=True, slots=True)
class _Scope:
    """The sums around an expression."""

    variables: Mapping[str, str]
    """Variable of the innermost sum over each axis."""
    names: Mapping[str, tuple[str, str]]
    """Axis and new name of each variable in scope, by its written name."""
    avoid: frozenset[str]
    """Names of axes and coordinates."""
    taken: frozenset[str]
    """All names that the expression uses, and the new names in scope."""
    labels: Mapping[str, frozenset[str]]
    """Coordinates of each axis."""

    def enter(self, node: Reduce) -> _Scope:
        """Return the scope inside ``node``.

        A variable gets a new name if its own could be read as something else: as an
        axis, a coordinate, or the variable of another sum around it. The common
        ``age=age`` stays if the sum has no other one around it or inside it, and no
        coordinate is called ``age``: an alias in the sum may read that coordinate.
        """
        nested = bool(self.names) or any(
            isinstance(inner, Reduce) for inner in walk(node.body)
        )
        taken = set(self.taken)
        names = dict(self.names)
        for axis, var in node.bindings:
            unclear = (
                nested or any(var in names for names in self.labels.values())
                if var == axis
                else var in self.avoid or var in self.names
            )
            new = var
            if unclear:
                number = count(1)
                while new in taken:
                    new = f"{axis}_sum{next(number)}"
                taken.add(new)
            names[var] = (axis, new)
        own = {axis: names[var][1] for axis, var in node.bindings}
        return replace(
            self,
            variables={**self.variables, **own},
            names=names,
            taken=frozenset(taken),
        )


def _cell_axes_needed(expr: Expr, scope: _Scope) -> Iterator[str]:
    """Yield the axes that ``expr`` reads at a current cell in any case."""
    if isinstance(expr, Subscript):
        bare = {idx.axis for idx in expr.indices if idx.coord is None}
        summed = {idx.axis for idx in expr.indices if idx.coord in scope.names}
        yield from (
            axis
            for axis in bare - set(scope.names)
            if axis in summed or axis not in scope.variables
        )
    elif isinstance(expr, Apply):
        for arg in expr.args:
            yield from _cell_axes_needed(arg, scope)
    elif isinstance(expr, HistoryOp):
        for part in (expr.body, *(value for _, value in expr.options)):
            yield from _cell_axes_needed(part, scope)
    elif isinstance(expr, Reduce):
        yield from _cell_axes_needed(expr.body, scope.enter(expr))


def _bind(expr: Expr, scope: _Scope, context: _Context) -> Expr:
    # A plain name is a parameter or a scalar, also if a sum variable has this name.
    if isinstance(expr, Subscript):
        indices = tuple(_bind_index(idx, scope, context.free) for idx in expr.indices)
        layout = context.layouts.get(expr.name, ())
        if len(layout) == len(indices) and {i.axis for i in indices} == set(layout):
            indices = tuple(sorted(indices, key=lambda idx: layout.index(idx.axis)))
        return expr if indices == expr.indices else replace(expr, indices=indices)
    if isinstance(expr, Apply):
        args = tuple(_bind(arg, scope, context) for arg in expr.args)
        same = all(new is old for new, old in zip(args, expr.args, strict=True))
        return expr if same else replace(expr, args=args)
    if isinstance(expr, HistoryOp):
        body = _bind(expr.body, scope, context)
        options = tuple(
            (name, _bind(value, scope, context)) for name, value in expr.options
        )
        return replace(expr, body=body, options=options)
    if isinstance(expr, Reduce):
        inner = scope.enter(expr)
        bindings = tuple(inner.names[var] for _, var in expr.bindings)
        body = _bind(expr.body, inner, context)
        if body is expr.body and bindings == expr.bindings:
            return expr
        return replace(expr, bindings=bindings, body=body)
    return expr


def _bind_index(idx: AxisIndex, scope: _Scope, free: frozenset[str]) -> AxisIndex:
    if idx.coord is not None:
        axis, name = scope.names.get(idx.coord, ("", idx.coord))
        if axis != idx.axis and idx.coord in scope.labels.get(idx.axis, ()):
            # ``U[a:s]`` in ``sum_over(..., s=s)``: the coordinate ``s`` of ``a``.
            return idx
        return idx if name == idx.coord else replace(idx, coord=name)
    if idx.axis in scope.names:
        # A variable used as a label, as in ``sum_over(I[a], age=a)``.
        axis, name = scope.names[idx.axis]
        return idx if name == idx.axis else AxisIndex(axis=axis, coord=name)
    if idx.axis in free or idx.axis not in scope.variables:
        return idx
    return AxisIndex(axis=idx.axis, coord=scope.variables[idx.axis])


def bind_flow_axes(
    body: Expr,
    axes: Sequence[str],
    *,
    axis_coords: Mapping[str, Sequence[str]],
) -> tuple[tuple[tuple[str, str], ...], Expr]:
    """Bind the axes that the written-out inflow of a transition sums over.

    The axis itself is the variable, as in ``age=age``, unless a coordinate of some
    axis has this name. ``U[a:a]`` would then be the summed cell instead of the
    coordinate ``a``, also if it comes from an alias that is inlined later.

    Args:
        body: Flow for one cell, with a bare index for each summed axis.
        axes: Axes to sum over.
        axis_coords: Coordinates of every axis.

    Returns:
        The axis and variable of each binding, and the body that belongs to them.

    Examples:
        >>> from op_system._ir import parse_expr_to_ir, unparse_ir
        >>> flow = parse_expr_to_ir("U[a:a] * W[a]", lower_helpers=True)
        >>> bindings, body = bind_flow_axes(
        ...     flow, ["a"], axis_coords={"a": ["p", "a"]}
        ... )
        >>> bindings, unparse_ir(body)
        ((('a', 'a_flow'),), 'U[a:a] * W[a:a_flow]')
    """
    labels = {str(c) for values in axis_coords.values() for c in values}
    clashes = [axis for axis in axes if axis in labels]
    if not clashes:
        return tuple((axis, axis) for axis in axes), body
    taken = {*labels, *axis_coords}
    for node in walk(body):
        if isinstance(node, (Sym, Subscript)):
            taken.add(node.name)
        if isinstance(node, Subscript):
            # Such as the source ``s:i`` of a routed transition.
            taken.update(name for i in node.indices for name in (i.axis, i.coord or ""))
        if isinstance(node, Reduce):
            taken.update(var for _, var in node.bindings)
    variables = {}
    for axis in clashes:
        name = f"{axis}_flow"
        number = count(1)
        while name in taken:
            name = f"{axis}_flow{next(number)}"
        taken.add(name)
        variables[axis] = name
    bindings = tuple((axis, variables.get(axis, axis)) for axis in axes)
    return bindings, _bind_bare(body, variables)


def _bind_bare(expr: Expr, variables: Mapping[str, str]) -> Expr:
    """Write bare indices with the variable of their axis.

    Returns:
        ``expr`` without bare indices on the axes of ``variables``, except in a sum
        that uses the name of the axis as its own variable.
    """
    if isinstance(expr, Subscript):
        indices = tuple(
            AxisIndex(idx.axis, variables[idx.axis])
            if idx.coord is None and idx.axis in variables
            else idx
            for idx in expr.indices
        )
        return replace(expr, indices=indices)
    if isinstance(expr, Apply):
        return replace(expr, args=tuple(_bind_bare(a, variables) for a in expr.args))
    if isinstance(expr, HistoryOp):
        options = tuple(
            (name, _bind_bare(value, variables)) for name, value in expr.options
        )
        return replace(expr, body=_bind_bare(expr.body, variables), options=options)
    if isinstance(expr, Reduce):
        own = {var for _, var in expr.bindings}
        outer = {axis: var for axis, var in variables.items() if axis not in own}
        return replace(expr, body=_bind_bare(expr.body, outer))
    return expr


def transition_axes(
    source: Iterable[PinnedToken | WildcardToken],
    target: Iterable[PinnedToken | WildcardToken],
    name: object,
) -> set[str]:
    """Find the axes that a transition runs over, whatever its rate reads.

    Args:
        source: Selector tokens of the source state.
        target: Selector tokens of the target state.
        name: Name of the transition, which may be a template.

    Returns:
        Axis names, without the alias of a routed axis such as ``imm:i``.
    """
    axes = {
        token.axis.partition(":")[0].strip()
        for token in (*source, *target)
        if isinstance(token, WildcardToken)
    }
    if isinstance(name, str):
        axes |= _extract_placeholders_from_expr(name)
    return axes


def template_layouts(templates: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Find the declared axes of each template by its name.

    Returns:
        The axes by base name, without templates that pin an axis.

    Examples:
        >>> template_layouts(["S[loc, age]", "total", "f[age=old]"])
        {'S': ('loc', 'age'), 'total': ()}
    """
    layouts = {}
    for template in templates:
        base, tokens = parse_selector(template)
        axes = tuple(t.axis for t in tokens if isinstance(t, WildcardToken))
        if len(axes) == len(tokens):
            layouts[base] = axes
    return layouts
