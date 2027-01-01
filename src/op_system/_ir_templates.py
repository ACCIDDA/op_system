"""IR-level template expansion.

Mirrors the inline template-substitution semantics of
:func:`op_system._templates._apply_template_substitutions` but operates on
typed IR rather than expression strings.

Two rewrite modes are supported per ``Subscript``:

- **Named expansion**: ``S[age]`` with ``assignment={"age": "0_5"}`` becomes
  ``Sym(name="S__age_0_5")`` - a scalar reference to the expanded state.
- **Shaped-parameter indexing**: when the base name is a registered shaped
  parameter and the placeholder axes match the registered axes, the
  ``AxisIndex`` entries are rewritten to literal integer coords resolved
  via ``axis_lookup`` (so ``theta[imm]`` becomes ``theta[5]`` into the
  shaped buffer).

This module is intentionally pure: it does not touch compile / normalize.
It exists to back the eventual replacement of string-based alias and
template expansion in ``_normalize.py``.
"""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING, TypeAlias

from ._ir import (
    Apply,
    AxisIndex,
    AxisKind,
    Expr,
    HistoryOp,
    Literal,
    Reduce,
    Subscript,
    Sym,
    _map_children,
    free_symbols,
    substitute,
)
from ._templates import _build_axis_positions, _render_template_name

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence


#: Result cache for :func:`expand_inline_templates`, mapping a cache key to
#: ``(key node, expanded result)``. Storing the node the entry was computed
#: for is what makes an ``id()``-based key safe: it cannot be freed while
#: the entry lives, so no later node can reuse its address, and the
#: identity re-check catches any other way two keys could collide. A bare
#: result here would be returned for the wrong node silently -- wrong
#: equations, not a compile error (issue #200).
_ExpandResultMemo: TypeAlias = dict[tuple[object, ...], tuple[Expr, Expr]]


def _expandable_axes(indices: Sequence[AxisIndex]) -> list[str] | None:
    """Return the list of bare-identifier axis names from ``indices``.

    Returns ``None`` if any index carries a literal coord, in
    which case the subscript is not eligible for template expansion.
    """
    out: list[str] = []
    for idx in indices:
        if idx.coord is not None:
            return None
        out.append(idx.axis)
    return out


def _rewrite_shaped_indices(
    axes: Sequence[str],
    *,
    assignment: Mapping[str, str],
    registered: tuple[str, ...],
    axis_positions: Mapping[str, Mapping[str, int]],
) -> tuple[AxisIndex, ...] | None:
    """Rewrite shaped-parameter placeholders to literal integer coords.

    Returns:
        Tuple of literal-coord ``AxisIndex`` entries, or ``None`` if the
        axes don't match the registered axes order, an axis is missing
        from ``axis_positions``, or a coord isn't in its axis.
    """
    if tuple(axes) != registered:
        return None
    out: list[AxisIndex] = []
    for ax in registered:
        positions = axis_positions.get(ax)
        coord = assignment.get(ax)
        if positions is None or coord is None or coord not in positions:
            return None
        out.append(AxisIndex(axis="", coord=str(positions[coord])))
    return tuple(out)


def _expand_subscript(
    sub: Subscript,
    *,
    assignment: Mapping[str, str],
    shaped_params: Mapping[str, tuple[str, ...]],
    axis_positions: Mapping[str, Mapping[str, int]] | None,
) -> Expr:
    if any(idx.kind is AxisKind.COORD for idx in sub.indices):
        return _fill_indices(
            sub,
            assignment=assignment,
            shaped_params=shaped_params,
            axis_positions=axis_positions,
        )
    axes = _expandable_axes(sub.indices)
    if axes is None or not axes:
        return sub
    if any(ax not in assignment for ax in axes):
        return sub

    if sub.name in shaped_params and axis_positions is not None:
        new_indices = _rewrite_shaped_indices(
            axes,
            assignment=assignment,
            registered=shaped_params[sub.name],
            axis_positions=axis_positions,
        )
        if new_indices is None:
            return sub
        return Subscript(name=sub.name, indices=new_indices)

    rendered = _render_template_name(sub.name, list(axes), assignment)
    return Sym(name=rendered)


def mark_fixed_coordinates(
    expr: Expr, axis_coords: Mapping[str, Sequence[str]]
) -> Expr:
    """Mark the coordinates of partly fixed references, such as ``M[age, loc:x]``.

    :func:`expand_inline_templates` then writes the reference with the name of its cell.
    With a bare ``age``, it would mean another cell where the expression is inserted.

    Args:
        expr: Expression without sums, so every coordinate is a fixed one.
        axis_coords: Coordinates of each axis.

    Returns:
        The expression with the kind ``COORD`` for these coordinates.
    """
    if not isinstance(expr, Subscript):
        return _map_children(expr, lambda e: mark_fixed_coordinates(e, axis_coords))
    if all(idx.coord is not None for idx in expr.indices):
        return expr
    return Subscript(
        expr.name,
        tuple(
            AxisIndex(idx.axis, idx.coord, AxisKind.COORD)
            if idx.coord in axis_coords.get(idx.axis, ())
            else idx
            for idx in expr.indices
        ),
    )


def _fill_indices(
    sub: Subscript,
    *,
    assignment: Mapping[str, str],
    shaped_params: Mapping[str, tuple[str, ...]],
    axis_positions: Mapping[str, Mapping[str, int]] | None,
) -> Expr:
    """Fill in the bare indices next to coordinates that a sum resolved.

    Returns:
        The reference by position, such as ``K[1, 0]`` for ``K[age, age:young]`` and
        the current cell ``old``, or with the indices that are known so far.
    """
    indices = tuple(
        AxisIndex(idx.axis, assignment[idx.axis], AxisKind.COORD)
        if idx.coord is None and idx.axis in assignment
        else idx
        for idx in sub.indices
    )
    axes = tuple(idx.axis for idx in indices)
    if axis_positions is not None and shaped_params.get(sub.name) == axes:
        positions = [
            axis_positions.get(idx.axis, {}).get(idx.coord or "") for idx in indices
        ]
        if None not in positions:
            return Subscript(
                sub.name, tuple(AxisIndex(axis="", coord=str(p)) for p in positions)
            )
    if sub.name not in shaped_params and all(
        idx.kind is AxisKind.COORD for idx in indices
    ):
        assigned = {idx.axis: idx.coord or "" for idx in indices}
        return Sym(_render_template_name(sub.name, list(axes), assigned))
    return sub if indices == sub.indices else Subscript(sub.name, indices)


def _resolve_axis_positions(
    axis_lookup: Mapping[str, Sequence[str]] | None,
    axis_positions: Mapping[str, Mapping[str, int]] | None,
    *,
    rewrites_possible: bool,
) -> Mapping[str, Mapping[str, int]] | None:
    """Return ``axis_positions``, building it from ``axis_lookup`` if needed.

    Building costs one pass over every coordinate, so it is skipped when no
    shaped-parameter rewrite can happen (no shaped parameters or an empty
    assignment) and when the caller already supplied the positions.

    Returns:
        The positions to thread through the expansion, or ``None``.
    """
    if axis_positions is not None or axis_lookup is None or not rewrites_possible:
        return axis_positions
    return _build_axis_positions(axis_lookup)


_EMPTY_AXES: frozenset[str] = frozenset()


def _free_axes_in(
    node: Expr,
    *,
    shaped: Mapping[str, tuple[str, ...]],
    memo: dict[int, frozenset[str]],
) -> frozenset[str]:
    """Return the set of placeholder axis names referenced under ``node``.

    Walks the IR subtree counting any unbound axis appearing inside a
    ``Subscript``. For shaped-parameter subscripts (whose axes are rewritten
    to literal integer coords by ``_rewrite_shaped_indices``), the
    registered axis tuple is included so callers using this set for
    disjoint-check pruning still descend when ``assignment`` covers them.
    ``Reduce`` bindings shadow outer names and are subtracted from the body
    set. Memoized by ``id(node)`` so repeated calls with the same memo
    visit each unique subtree at most once.
    """
    cached = memo.get(id(node))
    if cached is not None:
        return cached
    result = _compute_free_axes(node, shaped=shaped, memo=memo)
    memo[id(node)] = result
    return result


def _free_axes_subscript(
    node: Subscript, *, shaped: Mapping[str, tuple[str, ...]]
) -> frozenset[str]:
    if node.name in shaped:
        # Treat all registered axes as referenced so shaped rewrite
        # still fires when ``assignment`` covers them.
        return frozenset(shaped[node.name])
    out: set[str] = set()
    for idx in node.indices:
        if idx.coord is None and idx.axis:
            out.add(idx.axis)
    return frozenset(out) or _EMPTY_AXES


def _compute_free_axes(
    node: Expr,
    *,
    shaped: Mapping[str, tuple[str, ...]],
    memo: dict[int, frozenset[str]],
) -> frozenset[str]:
    if isinstance(node, Subscript):
        return _free_axes_subscript(node, shaped=shaped)
    if isinstance(node, Apply):
        acc: set[str] = set()
        for arg in node.args:
            acc |= _free_axes_in(arg, shaped=shaped, memo=memo)
        return frozenset(acc) or _EMPTY_AXES
    if isinstance(node, Reduce):
        body_axes = _free_axes_in(node.body, shaped=shaped, memo=memo)
        bound = {b for _, b in node.bindings}
        if not (bound and body_axes):
            return body_axes
        return (body_axes - bound) or _EMPTY_AXES
    if isinstance(node, HistoryOp):
        hist_acc: set[str] = set(_free_axes_in(node.body, shaped=shaped, memo=memo))
        for _, opt_expr in node.options:
            hist_acc |= _free_axes_in(opt_expr, shaped=shaped, memo=memo)
        return frozenset(hist_acc) or _EMPTY_AXES
    # Literal, Sym, and any other leaf node carry no free axes.
    return _EMPTY_AXES


def expand_inline_templates(
    expr: Expr,
    *,
    assignment: Mapping[str, str],
    shaped_params: Mapping[str, tuple[str, ...]] | None = None,
    axis_lookup: Mapping[str, Sequence[str]] | None = None,
    axis_positions: Mapping[str, Mapping[str, int]] | None = None,
    _free_axes_memo: dict[int, frozenset[str]] | None = None,
    _expand_result_memo: _ExpandResultMemo | None = None,
) -> Expr:
    """Expand placeholder subscripts in ``expr`` using ``assignment``.

    Args:
        expr: Root IR expression.
        assignment: Mapping from placeholder axis name to concrete coord
            string (e.g. ``{"age": "0_5", "pop": "p1"}``).
        shaped_params: Optional mapping from shaped-parameter base name to
            its registered axis tuple. When provided alongside
            ``axis_lookup`` or ``axis_positions``, subscripts whose base
            names match are rewritten to literal integer coords instead of
            being expanded to scalar symbols.
        axis_lookup: Optional mapping from axis name to its coord list,
            used to resolve shaped-parameter indices.
        axis_positions: Optional ``_build_axis_positions(axis_lookup)``,
            used instead of ``axis_lookup`` when given. Callers that expand
            once per coordinate build it once and pass it, so each call
            looks positions up rather than rebuilding them.
        _free_axes_memo: Optional id-keyed cache of the per-subtree
            unbound-axis set. When supplied, the walk short-circuits at
            compound nodes whose free-axis set is disjoint from
            ``assignment``. Callers that invoke this function repeatedly
            with the same root (e.g. per-coord alias pinning) should
            share one dict to avoid recomputing the cache. Caller-owned
            so callers control lifetime; pass an empty dict to enable.
        _expand_result_memo: Optional result cache keyed by
            ``(id(node), *sorted_projected_assignment_items)`` where the
            projected assignment contains only the axes actually free in
            the subtree.  Two calls that agree on the axes a subtree
            references but differ on irrelevant axes return the same
            expanded object, eliminating redundant rebuilds of heavy
            subtrees when only a "thin" LHS axis (e.g. ``loc`` in
            ``foi[age, loc]``) changes between cells.
            Caller-owned; pass an empty dict to enable.  Must NOT be
            shared across calls with a different root template.  Each
            entry stores the node it was computed for and is only reused
            for that same object -- see :data:`_ExpandResultMemo`.

    Returns:
        A new IR expression with templated subscripts expanded. Subscripts
        that are not eligible (literal coords, unknown axis
        names) are left untouched.

    Raises:
        TypeError: If ``expr`` contains an unsupported IR node type.
    """
    shaped = shaped_params or {}
    axis_positions = _resolve_axis_positions(
        axis_lookup, axis_positions, rewrites_possible=bool(shaped and assignment)
    )

    if isinstance(expr, (Literal, Sym)):
        return expr
    if isinstance(expr, Subscript):
        return _expand_subscript(
            expr,
            assignment=assignment,
            shaped_params=shaped,
            axis_positions=axis_positions,
        )
    # Compound nodes (Apply / Reduce / HistoryOp): skip the recursion entirely when
    # the cached free-axis set is disjoint from ``assignment``. This is
    # the dominant win for per-coord alias pinning where ``assignment``
    # is ``{<one-axis>: ...}`` but the body spans many axes (issue #145).
    if (
        _free_axes_memo is not None
        and assignment
        and _free_axes_in(expr, shaped=shaped, memo=_free_axes_memo).isdisjoint(
            assignment
        )
    ):
        return expr
    # Result cache: for compound nodes whose free-axis set is a STRICT
    # SUBSET of ``assignment.keys()``, two assignments that agree on the
    # relevant axes but differ on irrelevant ones produce the same
    # expanded subtree.  By projecting the assignment onto the free-axis
    # set before building the cache key we share that result instead of
    # rebuilding.  For ``foi[age, loc]`` the heavy 21-term sum only
    # references ``age``; its cache key omits ``loc``, so all 51 loc
    # variants of the same age value hit the same entry (issue #147).
    if _expand_result_memo is not None and assignment:
        fa_memo_used: dict[int, frozenset[str]] = (
            _free_axes_memo if _free_axes_memo is not None else {}
        )
        node_free = _free_axes_in(expr, shaped=shaped, memo=fa_memo_used)
        relevant = node_free & frozenset(assignment)
        cache_key: tuple[object, ...] = (
            id(expr),
            *sorted((k, assignment[k]) for k in relevant),
        )
        cached_result = _expand_result_memo.get(cache_key)
        if cached_result is not None and cached_result[0] is expr:
            return cached_result[1]
    else:
        cache_key = ()
    if isinstance(expr, Apply):
        result = _expand_apply(
            expr,
            assignment=assignment,
            shaped_params=shaped,
            axis_positions=axis_positions,
            free_axes_memo=_free_axes_memo,
            expand_result_memo=_expand_result_memo,
        )
    elif isinstance(expr, Reduce):
        result = _expand_reduce(
            expr,
            assignment=assignment,
            shaped_params=shaped,
            axis_positions=axis_positions,
            free_axes_memo=_free_axes_memo,
            expand_result_memo=_expand_result_memo,
        )
    elif isinstance(expr, HistoryOp):
        result = _expand_history_op(
            expr,
            assignment=assignment,
            shaped_params=shaped,
            axis_positions=axis_positions,
            free_axes_memo=_free_axes_memo,
            expand_result_memo=_expand_result_memo,
        )
    else:
        msg = f"unsupported IR node in expand_inline_templates: {type(expr).__name__}"
        raise TypeError(msg)
    if _expand_result_memo is not None and cache_key:
        _expand_result_memo[cache_key] = (expr, result)
    return result


def _expand_apply(  # ruff: ignore[too-many-arguments]
    expr: Apply,
    *,
    assignment: Mapping[str, str],
    shaped_params: Mapping[str, tuple[str, ...]],
    axis_positions: Mapping[str, Mapping[str, int]] | None,
    free_axes_memo: dict[int, frozenset[str]] | None,
    expand_result_memo: _ExpandResultMemo | None = None,
) -> Expr:
    new_args = tuple(
        expand_inline_templates(
            arg,
            assignment=assignment,
            shaped_params=shaped_params,
            axis_positions=axis_positions,
            _free_axes_memo=free_axes_memo,
            _expand_result_memo=expand_result_memo,
        )
        for arg in expr.args
    )
    if new_args == expr.args:
        return expr
    return Apply(op=expr.op, args=new_args)


def _expand_reduce(  # ruff: ignore[too-many-arguments]
    expr: Reduce,
    *,
    assignment: Mapping[str, str],
    shaped_params: Mapping[str, tuple[str, ...]],
    axis_positions: Mapping[str, Mapping[str, int]] | None,
    free_axes_memo: dict[int, frozenset[str]] | None,
    expand_result_memo: _ExpandResultMemo | None = None,
) -> Expr:
    # Reduce bindings shadow outer names: a bound name in this
    # scope should not be substituted from the outer assignment.
    bound = {bind for _, bind in expr.bindings}
    inner_assignment = (
        assignment
        if not bound
        else {k: v for k, v in assignment.items() if k not in bound}
    )
    new_body = expand_inline_templates(
        expr.body,
        assignment=inner_assignment,
        shaped_params=shaped_params,
        axis_positions=axis_positions,
        _free_axes_memo=free_axes_memo,
        _expand_result_memo=expand_result_memo,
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


def _expand_history_op(  # ruff: ignore[too-many-arguments]
    expr: HistoryOp,
    *,
    assignment: Mapping[str, str],
    shaped_params: Mapping[str, tuple[str, ...]],
    axis_positions: Mapping[str, Mapping[str, int]] | None,
    free_axes_memo: dict[int, frozenset[str]] | None,
    expand_result_memo: _ExpandResultMemo | None = None,
) -> Expr:
    new_body = expand_inline_templates(
        expr.body,
        assignment=assignment,
        shaped_params=shaped_params,
        axis_positions=axis_positions,
        _free_axes_memo=free_axes_memo,
        _expand_result_memo=expand_result_memo,
    )
    new_options = tuple(
        (
            k,
            expand_inline_templates(
                opt_expr,
                assignment=assignment,
                shaped_params=shaped_params,
                axis_positions=axis_positions,
                _free_axes_memo=free_axes_memo,
                _expand_result_memo=expand_result_memo,
            ),
        )
        for k, opt_expr in expr.options
    )
    if new_body is expr.body and new_options == expr.options:
        return expr
    return HistoryOp(kind=expr.kind, body=new_body, options=new_options)


__all__ = [
    "expand_inline_templates",
    "expand_over_axes",
    "free_axes",
    "inline_aliases",
    "mark_fixed_coordinates",
]

_CYCLE_WHITE = 0
_CYCLE_GREY = 1
_CYCLE_BLACK = 2


def _collect_subscript_axes(
    sub: Subscript,
    *,
    shaped: Mapping[str, tuple[str, ...]],
    out: dict[str, None],
) -> None:
    if sub.name in shaped:
        return
    for idx in sub.indices:
        if idx.coord is not None:
            continue
        if idx.axis:
            out.setdefault(idx.axis, None)


def _walk_for_axes(
    node: Expr,
    *,
    shaped: Mapping[str, tuple[str, ...]],
    seen: dict[str, None],
) -> None:
    if isinstance(node, (Literal, Sym)):
        return
    if isinstance(node, Subscript):
        _collect_subscript_axes(node, shaped=shaped, out=seen)
        return
    if isinstance(node, Apply):
        for arg in node.args:
            _walk_for_axes(arg, shaped=shaped, seen=seen)
        return
    if isinstance(node, Reduce):
        _walk_for_axes(node.body, shaped=shaped, seen=seen)
        for _, bind in node.bindings:
            seen.pop(bind, None)
        return
    if isinstance(node, HistoryOp):
        _walk_for_axes(node.body, shaped=shaped, seen=seen)
        for _, opt_expr in node.options:
            _walk_for_axes(opt_expr, shaped=shaped, seen=seen)


def free_axes(
    expr: Expr,
    *,
    shaped_params: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[str, ...]:
    """Collect free (unbound, non-literal) axis names referenced by ``expr``.

    Walks the IR and gathers every bare-identifier axis appearing inside a
    ``Subscript`` whose base name is *not* a registered shaped parameter.
    Literal-coord positions are skipped. Order is deterministic: first
    appearance in pre-order traversal wins.

    Args:
        expr: Root IR expression.
        shaped_params: Optional mapping of shaped-parameter base names
            (whose subscripts are rewritten to literal indices rather than
            expanded into scalar symbols).

    Returns:
        Tuple of distinct axis names in first-seen order.
    """
    shaped = shaped_params or {}
    seen: dict[str, None] = {}
    _walk_for_axes(expr, shaped=shaped, seen=seen)
    return tuple(seen)


def expand_over_axes(
    expr: Expr,
    *,
    axes: Iterable[str],
    axis_lookup: Mapping[str, Sequence[str]],
    shaped_params: Mapping[str, tuple[str, ...]] | None = None,
) -> list[tuple[dict[str, str], Expr]]:
    """Cross-expand ``expr`` over the coordinate product of ``axes``.

    For every combination of coords drawn from ``axis_lookup[ax]`` for each
    ``ax in axes``, builds an assignment and applies
    :func:`expand_inline_templates` to ``expr``.

    Args:
        expr: Root IR expression to expand.
        axes: Axis names to cross-expand over. Typical callers pass
            ``placeholder_axes(expr, shaped_params=...)``.
        axis_lookup: Mapping of axis name to its ordered coord list. Must
            contain every entry in ``axes``.
        shaped_params: Optional shaped-parameter registry forwarded to
            :func:`expand_inline_templates`.

    Returns:
        List of ``(assignment, expanded_expr)`` pairs, one per coordinate
        combination. When ``axes`` is empty, returns ``[({}, expr)]``.
    """
    axis_list = list(axes)
    if not axis_list:
        return [({}, expr)]

    coord_lists = [list(axis_lookup[ax]) for ax in axis_list]
    axis_positions = _build_axis_positions(axis_lookup)
    out: list[tuple[dict[str, str], Expr]] = []
    for combo in product(*coord_lists):
        assignment = dict(zip(axis_list, combo, strict=True))
        out.append((
            assignment,
            expand_inline_templates(
                expr,
                assignment=assignment,
                shaped_params=shaped_params,
                axis_positions=axis_positions,
            ),
        ))
    return out


def _discard(expr: Expr) -> None:
    """Ignore ``expr``: the retain hook for a memo that is a plain ``dict``."""


# Subclasses ``dict`` rather than ``UserDict``: this is the hottest cache in
# the compiler (millions of lookups on large specs) and ``UserDict`` routes
# every one through a pure-Python ``__getitem__``.
class _InlineMemo(dict[int, frozenset[str]]):  # ruff: ignore[subclass-builtin]
    """A ``free_symbols`` memo that is safe to share across inline calls.

    :func:`op_system._ir.free_symbols` caches subtree results under
    ``id(node)``, which is unique only among *live* objects. That is sound
    for the alias bodies a caller holds for the memo's whole lifetime, but
    NOT for a root built for one call, or for the intermediate trees
    :func:`inline_aliases` builds on its way to a fixed point: each round's
    tree is freed as soon as the next round supersedes it, and a later
    allocation can land on the same address and inherit the stale entry. The
    observable symptom is an alias reference silently left un-inlined --
    nondeterministically, and for only some cells of a template.

    Retaining those trees for as long as the memo lives keeps every
    memoized address unique, so a cached entry always describes the node it
    was computed for. This subclasses ``dict`` so it drops into every
    existing ``memo=`` parameter unchanged; a plain ``dict`` still works but
    reintroduces the collision, so any memo shared across
    :func:`inline_aliases` calls should be an ``_InlineMemo``.
    """

    __slots__ = ("_body_refs", "_retained")

    def __init__(self) -> None:
        super().__init__()
        self._retained: list[Expr] = []
        self._body_refs: tuple[Mapping[str, Expr], dict[str, frozenset[str]]] | None = (
            None
        )

    def retain(self, expr: Expr) -> None:
        """Keep ``expr`` alive for the remaining lifetime of this memo."""
        self._retained.append(expr)

    def body_refs_for(self, aliases: Mapping[str, Expr]) -> dict[str, frozenset[str]]:
        """Return this batch's cross-reference cache for ``aliases``.

        Which alias names each alias body references is the dominant
        non-substitute cost of :func:`inline_aliases`, and batch passes
        call it many times against one mapping -- so the result is worth
        caching across calls, but only for as long as that batch runs.
        Hanging it on the memo gives it exactly that lifetime; it used to
        live in a module-level dict keyed by ``id(aliases)``, which never
        evicted and so pinned every alias mapping any compile had ever
        seen.

        Returns:
            A dict cache, empty on first use, shared by every call that
            passes this memo and the same ``aliases`` mapping.
        """
        entry = self._body_refs
        if entry is None or entry[0] is not aliases:
            entry = (aliases, {})
            self._body_refs = entry
        return entry[1]


def _detect_alias_cycle(
    aliases: Mapping[str, Expr],
    *,
    memo: dict[int, frozenset[str]] | None = None,
) -> list[str] | None:
    """Return a cycle of alias names if one exists, else ``None``.

    Builds a name -> referenced-alias-names graph (only edges into the
    alias namespace itself count) and DFS-checks for a back edge.

    Args:
        aliases: Mapping of alias name to IR body.
        memo: Optional identity-keyed ``free_symbols`` cache (shared
            with downstream ``inline_aliases`` calls to avoid
            recomputing per-body free-symbol sets).
    """
    keys = set(aliases)
    if memo is None:
        memo = {}
    graph: dict[str, frozenset[str]] = {
        name: frozenset(free_symbols(body, memo=memo) & keys)
        for name, body in aliases.items()
    }

    color: dict[str, int] = dict.fromkeys(graph, _CYCLE_WHITE)
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        color[node] = _CYCLE_GREY
        stack.append(node)
        for nxt in graph[node]:
            if color[nxt] == _CYCLE_GREY:
                i = stack.index(nxt)
                return [*stack[i:], nxt]
            if color[nxt] == _CYCLE_WHITE:
                found = visit(nxt)
                if found is not None:
                    return found
        color[node] = _CYCLE_BLACK
        stack.pop()
        return None

    for n in graph:
        if color[n] == _CYCLE_WHITE:
            cyc = visit(n)
            if cyc is not None:
                return cyc
    return None


def inline_aliases(  # ruff: ignore[complex-structure, too-many-arguments]
    expr: Expr,
    aliases: Mapping[str, Expr],
    *,
    max_depth: int = 64,
    memo: dict[int, frozenset[str]] | None = None,
    skip_cycle_check: bool = False,
    result_memo: dict[int, Expr] | None = None,
) -> Expr:
    """Fixed-point inline ``Sym`` references that match ``aliases`` keys.

    Repeatedly applies :func:`op_system._ir.substitute` until no free
    symbols in the result are in ``aliases``, or ``max_depth`` is reached.

    Aliases may reference one another transitively; this function expands
    chains in one pass per iteration. Self-referential or mutually
    recursive aliases are rejected up front via a cycle check.

    Args:
        expr: Root IR expression to inline into.
        aliases: Mapping from alias name (a ``Sym`` name) to its IR body.
            Keys are expected to be fully expanded alias names (after
            template expansion), and bodies are expected to be IR.
        max_depth: Safety bound on the number of substitution rounds.
        memo: Optional identity-keyed cache shared with
            :func:`op_system._ir.free_symbols`. Pass a single memo across
            many inline calls that share the same alias bodies to avoid
            re-walking each body per equation. A memo shared this way must
            be an :class:`_InlineMemo`, not a plain ``dict`` -- see that
            class for why.
        skip_cycle_check: If ``True``, bypass :func:`_detect_alias_cycle`.
            Callers that batch-inline many expressions against the same
            ``aliases`` mapping should validate once and set this flag on
            subsequent calls.
        result_memo: Optional identity-keyed cache mapping ``id(expr)`` to
            the fully-inlined result. When the same IR object is inlined
            many times against the same ``aliases`` (e.g. one template's
            synthesized IR shared across many state cells), pass a
            single dict to amortize the substitution work across calls.
            Keys the ROOT passed in, which every caller holds for the
            cache's whole lifetime (in ``parsed`` /
            ``equations_ir_pre_inline``) -- that is what keeps an
            ``id()`` key sound here, and a caller that ever passes a
            freshly-built root instead would silently get another
            expression's result back.

    Returns:
        A new IR expression with all alias references resolved.

    Raises:
        ValueError: If the alias graph contains a cycle, or if expansion
            does not converge within ``max_depth`` iterations.
    """
    if not aliases:
        return expr
    if result_memo is not None:
        cached_result = result_memo.get(id(expr))
        if cached_result is not None:
            return cached_result

    if not skip_cycle_check:
        cycle = _detect_alias_cycle(aliases)
        if cycle is not None:
            msg = f"alias cycle detected: {' -> '.join(cycle)}"
            raise ValueError(msg)

    if memo is None:
        memo = _InlineMemo()
    # A keys view, not ``set(aliases)``: per-cell alias maps have one entry
    # per coordinate, and building that set on every call made inlining
    # every cell quadratic in the axis size. ``symbols & keys`` iterates
    # only ``symbols`` (issue #267).
    keys = aliases.keys()
    # Precompute, for each alias body, which other alias names it references.
    # The next "live" set after a substitution is exactly the union of these
    # entries over the just-inlined names, so we never need to re-walk the
    # substituted expression with ``free_symbols`` (which on large inlined
    # bodies dominates inline cost when many equations share one alias).
    # Cached on the memo so batch-inlining many expressions against the
    # same alias mapping pays this O(|aliases| * body_size) cost only once
    # rather than once per call (issue #145), while still being released
    # when the batch ends (issue #200).
    #
    # The precompute is LAZY: ``body_refs`` is built one alias at a time,
    # only for aliases that actually appear in the expression being inlined
    # (and transitively in their bodies). Eagerly precomputing for every
    # alias OOMs on continuum specs where ``aliases`` has O(thousands) of
    # per-cell entries, even when the expression being inlined references
    # only one of them (issue #147 followup).
    body_refs = (
        memo.body_refs_for(aliases)
        if isinstance(memo, _InlineMemo)
        else {}  # plain-dict memo: correct, just unshared across calls
    )

    def _refs_for(name: str) -> frozenset[str]:
        cached = body_refs.get(name)
        if cached is not None:
            return cached
        refs = frozenset(free_symbols(aliases[name], memo) & keys)
        body_refs[name] = refs
        return refs

    # Every tree walked with ``memo`` must outlive it -- see
    # :class:`_InlineMemo`. The caller holds the alias bodies, but may have
    # built ``expr`` for this call only.
    retain = getattr(memo, "retain", _discard)
    retain(expr)
    current = expr
    live = frozenset(free_symbols(current, memo) & keys)
    for _ in range(max_depth):
        if not live:
            if result_memo is not None:
                result_memo[id(expr)] = current
            return current
        mapping = {name: aliases[name] for name in live}
        current = substitute(current, mapping, memo)
        retain(current)
        next_live: set[str] = set()
        for name in live:
            next_live |= _refs_for(name)
        live = frozenset(next_live)

    msg = f"alias inlining did not converge within {max_depth} iterations"
    raise ValueError(msg)
