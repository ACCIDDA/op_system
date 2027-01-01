"""op_system._vectorize.

Vectorized compile path for templated RHS specifications.

Strategy: emit one shaped tensor expression per state template, operating on
buffers reshaped from contiguous slices of the flat state vector. For numpy
this slashes interpreter overhead; for JAX it slashes JIT compile time
massively because the emitted graph is O(#templates) instead of O(#cells).

Falls back to the scalar compile path if the spec doesn't fit the supported
subset (mixed scalar/templated states, IR lowering limitations, expressions
of an alias that differ between its cells, etc.).

Supported subset (v1):
- All states are pure-template wildcard entries (e.g. ``S[age, vax]``).
- Aliases are either scalar or pure-template wildcard entries.
- Equation/alias expressions reference only: scalar params, ``t``, ``np``,
  templated states, templated aliases, shaped params, and Python arithmetic.

Anything outside that subset triggers fallback to the scalar engine.
"""

from __future__ import annotations

import ast
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations as _comb
from itertools import product
from operator import mul
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
from array_api_compat import numpy as _numpy_namespace

from op_system._array import _asarray, array_namespace
from op_system._ir import (
    Apply,
    AxisIndex,
    AxisKind,
    HistoryOp,
    Literal,
    Reduce,
    Subscript,
    Sym,
    extract_common_subexpressions,
    walk,
)
from op_system._ir_lower import (
    HistorySignals,
    UnsupportedIRLoweringError,
    lower_to_vector_ast,
)
from op_system._state_helpers import _bind_quadrature_weights, _bind_sum_state
from op_system._templates import _render_template_name
from op_system.compile import (
    _check_numeric_dtype,
    _compile_bound_expr,
    _validate_state_vector,
)
from op_system.compile import (
    _CompiledExpression as _CompiledExpression,  # ruff: ignore[useless-import-alias]
)

if TYPE_CHECKING:
    from op_system._ir import Expr
    from op_system._ir_lower import HistorySignal
    from op_system._normalize_ir import StateTemplate
    from op_system.compile import EvalFn, Float64Array, PytreeEvalFn, StateDict
    from op_system.specs import NormalizedRhs
else:
    Float64Array = Any
    StateDict = Any


# ---------------------------------------------------------------------------
# Bail diagnostics
# ---------------------------------------------------------------------------

#: Environment variable that enables stderr logging of bail reasons.
#:
#: When set to any non-empty/non-zero value (e.g. ``OP_SYSTEM_DEBUG_VECTOR_PLAN=1``)
#: each location in :func:`build_vector_plan` that gives up emits a short
#: line to stderr explaining why, plus the final reason is exposed via
#: :func:`last_vector_plan_bail_reason`.
_VECTOR_PLAN_DEBUG_ENV: str = "OP_SYSTEM_DEBUG_VECTOR_PLAN"

#: Mutable holder for the most recently recorded bail reason (or ``None``
#: if no recent bail).  Always overwritten on each :func:`build_vector_plan`
#: call.  Inspected by tests and by :func:`last_vector_plan_bail_reason`.
_LAST_BAIL_REASON: list[str | None] = [None]


def _vector_plan_debug_enabled() -> bool:
    """Return True if the bail-reason debug env var is set to a truthy value."""
    raw = os.environ.get(_VECTOR_PLAN_DEBUG_ENV, "").strip().lower()
    return raw not in {"", "0", "false", "no", "off"}


def _bail(reason: str) -> None:
    """Record a bail reason for later inspection.

    Callers invoke ``_bail("...")`` immediately before ``return None`` at
    each fall-back site so the cause of a ``build_vector_plan`` rejection
    is discoverable.  Set ``OP_SYSTEM_DEBUG_VECTOR_PLAN=1`` to print the
    reason to stderr.
    """
    _LAST_BAIL_REASON[0] = reason
    if _vector_plan_debug_enabled():
        sys.stderr.write(f"[op_system vector-plan] bail: {reason}\n")


def last_vector_plan_bail_reason() -> str | None:
    """Return the most recently recorded bail reason, or ``None``.

    Useful in tests and interactive debugging to inspect why
    :func:`build_vector_plan` returned ``None`` without setting the
    ``OP_SYSTEM_DEBUG_VECTOR_PLAN`` env var globally.
    """
    return _LAST_BAIL_REASON[0]


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------


def _compile_vector_expr(tree: ast.Expression, *, filename: str) -> _CompiledExpression:
    """Compile validated vector AST with the shared reusable binding function.

    Returns:
        Original inspection code, callable and ordered free environment names.
    """
    return _compile_bound_expr(tree, filename=filename)


class _ExpressionCompiler(Protocol):
    """Optional local consumer of the generated, validated expression AST."""

    def __call__(self, tree: ast.Expression, *, filename: str) -> _CompiledExpression:
        """Compile an expression without retaining model values."""
        ...


@dataclass(frozen=True, slots=True)
class _BufferTemplate:
    """Records a templated buffer (state or alias) for the rewriter."""

    base: str
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    expanded_names: tuple[str, ...]
    coord_assignments: tuple[Mapping[str, str], ...]
    offset: int  # only meaningful for state templates; 0 otherwise


@dataclass(frozen=True, slots=True)
class _ScalarBinding:
    """Records a scalar (non-templated) symbol exposed to the env."""

    name: str  # symbol seen by expressions
    source: str  # state name / alias name / param name
    kind: str  # "state" | "alias" | "param"


@dataclass(frozen=True, slots=True)
class _EqGroup:
    """Plan for a single state template's equations.

    Each code yields an array of shape ``vec_shape`` (in ``vec_axes`` order).
    There are ``prod(unroll_shape)`` codes, one per Cartesian combination of
    ``unroll_axes`` coords. At eval time the per-code outputs are stacked into
    shape ``unroll_shape + vec_shape`` then transposed via ``assembly_perm``
    so the trailing flatten matches the template's natural cell order.
    """

    base: str
    codes: tuple[_CompiledExpression, ...]
    vec_axes: tuple[str, ...]
    vec_shape: tuple[int, ...]
    unroll_axes: tuple[str, ...]
    unroll_shape: tuple[int, ...]
    assembly_perm: tuple[int, ...]
    full_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _VectorPlan:
    """Compiled plan for vectorized evaluation of one RHS spec."""

    state_templates: tuple[_BufferTemplate, ...]
    alias_templates: tuple[_BufferTemplate, ...]
    param_templates: tuple[_BufferTemplate, ...]
    alias_codes: tuple[tuple[str, _CompiledExpression, tuple[int, ...]], ...]
    eq_groups: tuple[_EqGroup, ...]
    n_state: int
    # Shaped params declared by the normalizer (e.g. user-registered
    # hierarchical fields that don't appear as expanded scalar params) but
    # which equation/alias bodies subscript by axis name. Each entry is
    # ``(base, axes, shape)``; the eval_fn assembles ``<base>_buf`` from a
    # caller-supplied array passed under the bare base name.
    extra_param_buffers: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...] = ()
    # Plan-level CSE temporaries: computed once after alias buffers are
    # assembled, before equation evaluation. Each entry is ``(name, code)``
    # where ``code`` evaluates to an array shaped to the common template axes.
    cse_codes: tuple[tuple[str, _CompiledExpression], ...] = ()
    exact_shape_params: frozenset[str] = frozenset()
    history_signals: tuple[HistorySignal, ...] = ()


@dataclass(frozen=True, slots=True)
class _LoweringContext:
    """Shared lowering configuration for IR-to-AST code generation."""

    buffer_axes: Mapping[str, tuple[str, ...]]
    axis_names: frozenset[str]
    reducible_axes: frozenset[str]
    axis_weights: Mapping[str, tuple[float, ...]] | None
    axis_coords: Mapping[str, tuple[str, ...]] | None
    axis_types: Mapping[str, str] | None
    shaped_param_axes: Mapping[str, tuple[str, ...]] | None
    compile_expression: _ExpressionCompiler = _compile_vector_expr
    signals: HistorySignals = field(default_factory=HistorySignals)


def _compile_ir_expr(
    expr: Expr,
    *,
    target_axes: tuple[str, ...],
    context: _LoweringContext,
    filename: str,
    axis_alias: Mapping[str, str] | None = None,
) -> _CompiledExpression | None:
    """Lower IR to AST and compile a reusable expression function.

    ``axis_alias`` maps synthetic target labels (such as a routed target
    ``imm#to``) to their real axes, as for same-axis-twice reductions.

    Returns:
        Compiled function and inspection code on success, otherwise ``None``.
    """
    try:
        body = lower_to_vector_ast(
            expr,
            target_axes=target_axes,
            buffer_axes=context.buffer_axes,
            axis_names=context.axis_names | frozenset(axis_alias or {}),
            axis_alias=axis_alias,
            reducible_axes=context.reducible_axes,
            axis_weights=context.axis_weights,
            axis_coords=context.axis_coords,
            axis_types=context.axis_types,
            shaped_param_axes=context.shaped_param_axes,
            history_signals=context.signals,
        )
    except UnsupportedIRLoweringError:
        return None
    tree = ast.Expression(body=body)
    ast.fix_missing_locations(tree)
    try:
        return context.compile_expression(tree, filename=filename)
    except (ValueError, TypeError, SyntaxError):
        return None


def _compile_cse_bindings(
    *,
    bindings: tuple[tuple[str, Expr], ...],
    common_axes: tuple[str, ...],
    context: _LoweringContext,
) -> list[tuple[str, _CompiledExpression]] | None:
    """Compile template-level CSE bindings.

    Returns:
        List of ``(name, code)`` CSE bindings, or ``None`` on failure.
    """
    cse_codes_list: list[tuple[str, _CompiledExpression]] = []
    for name, binding_ir in bindings:
        code = _compile_ir_expr(
            binding_ir,
            target_axes=common_axes,
            context=context,
            filename="<op_system_cse>",
        )
        if code is None:
            return None
        cse_codes_list.append((name, code))
    return cse_codes_list


def _compile_cse_eq_groups(
    *,
    state_buffers: list[_BufferTemplate],
    rewritten_irs: tuple[Expr, ...],
    context: _LoweringContext,
) -> list[_EqGroup] | None:
    """Compile rewritten CSE equations into vectorized equation groups.

    Returns:
        List of vectorized equation groups, or ``None`` on failure.
    """
    eq_groups: list[_EqGroup] = []
    for buf, rewritten_ir in zip(state_buffers, rewritten_irs, strict=True):
        code = _compile_ir_expr(
            rewritten_ir,
            target_axes=buf.axes,
            context=context,
            filename="<op_system_vec>",
        )
        if code is None:
            return None
        assembly_perm = tuple(range(len(buf.axes)))
        eq_groups.append(
            _EqGroup(
                base=buf.base,
                codes=(code,),
                vec_axes=buf.axes,
                vec_shape=buf.shape,
                unroll_axes=(),
                unroll_shape=(),
                assembly_perm=assembly_perm,
                full_shape=buf.shape,
            )
        )
    return eq_groups


class _CellLifter:
    """Rewrites the expression of one cell so that it can stand for many cells.

    Normalization writes ``S[age]`` and ``k[age]`` as ``S__age_y`` and ``k[0]`` in
    the cell for the first age. Such a reference names a fixed coordinate. It can be
    read as "the coordinate of the cell being computed" only if the two agree, so the
    result depends on the cell.
    """

    def __init__(
        self,
        name_to_template: Mapping[str, _BufferTemplate | StateTemplate],
        *,
        parameter_axes: Mapping[str, tuple[str, ...]],
        axis_coords: Mapping[str, tuple[str, ...]],
    ) -> None:
        self._templates = name_to_template
        self._parameter_axes = parameter_axes
        self._axis_coords = axis_coords
        self._coords: dict[str, Mapping[str, str]] = {}
        # Written-out sums name the cells of a parameter with one axis.
        self._parameter_cells = {
            _render_template_name(name, list(axes), {axes[0]: coord}): (name, str(i))
            for name, axes in parameter_axes.items()
            if len(axes) == 1
            for i, coord in enumerate(axis_coords.get(axes[0], ()))
        }
        # Cells often share one expression object, so look at each object once.
        # Keeping the expression keeps its identity from being reused.
        self._names_cells: dict[int, tuple[Expr, bool]] = {}
        #: History signals of the plan.
        self.signals = HistorySignals()

    def _by_position(self, node: Expr) -> Expr:
        """Write the cell of a parameter array as ``k[0]``, not as ``k__age_y``.

        Returns:
            The reference, or the same expression if it is something else.
        """
        if not isinstance(node, Sym) or node.name in self._templates:
            return node
        name, position = self._parameter_cells.get(node.name, ("", ""))
        return Subscript(name, (AxisIndex("", position),)) if name else node

    def _labels(self, node: Expr) -> tuple[tuple[str, str], ...]:
        """Find the fixed coordinates that a reference names.

        Returns:
            ``(axis, coordinate)`` by position, or an empty tuple for an expression
            that does not name a cell.
        """
        node = self._by_position(node)
        if isinstance(node, Sym):
            template = self._templates.get(node.name)
            if template is None or not template.axes:
                return ()
            if node.name not in self._coords:
                self._coords.update(
                    zip(
                        template.expanded_names, template.coord_assignments, strict=True
                    )
                )
            own = self._coords[node.name]
            return tuple((axis, own[axis]) for axis in template.axes)
        if not isinstance(node, Subscript) or any(
            index.axis or index.coord is None or not index.coord.isdigit()
            for index in node.indices
        ):
            return ()
        axes = self._parameter_axes.get(node.name, ())
        if len(axes) != len(node.indices):
            return ()
        labels = []
        for axis, index in zip(axes, node.indices, strict=True):
            coords = self._axis_coords.get(axis, ())
            position = int(str(index.coord))
            if position >= len(coords):
                return ()
            labels.append((axis, coords[position]))
        return tuple(labels)

    def names_cells(self, expr: Expr) -> bool:
        """Tell whether an expression names a cell of a buffer with axes.

        Returns:
            ``False`` if the expression is the same for every cell.
        """
        found = self._names_cells.get(id(expr))
        if found is None:
            found = expr, any(self._labels(node) for node in walk(expr))
            self._names_cells[id(expr)] = found
        return found[1]

    def lift(
        self, expr: Expr, coords: Mapping[str, str], axes: tuple[str, ...]
    ) -> Expr:
        """Rewrite the references in the expression of one cell.

        Args:
            expr: Expression of the cell.
            coords: Coordinates of the cell.
            axes: Axes along which one result stands for all cells. References that
                agree with ``coords`` are left free along them.

        Returns:
            The expression with indexed buffers. A history operator that reads
            another cell raises ``UnsupportedIRLoweringError``, because history
            signals cannot record it.
        """
        own = {axis: coords[axis] for axis in axes if axis in coords}
        return self._lift(expr, own, past=False)

    def _lift(self, node: Expr, own: Mapping[str, str], *, past: bool) -> Expr:
        node = self._by_position(node)
        labels = self._labels(node)
        if labels:
            free: set[str] = set()
            indices: list[AxisIndex] = []
            for axis, coord in labels:
                # An axis can label one position only.
                if own.get(axis) == coord and axis not in free:
                    free.add(axis)
                    indices.append(AxisIndex(axis=axis, kind=AxisKind.FREE))
                elif past:
                    msg = f"a history operator reads the fixed coordinate {coord!r}"
                    raise UnsupportedIRLoweringError(msg)
                else:
                    indices.append(
                        AxisIndex(axis=axis, coord=coord, kind=AxisKind.COORD)
                    )
            name = (
                self._templates[node.name].base
                if isinstance(node, Sym)
                else cast("Subscript", node).name
            )
            return Subscript(name=name, indices=tuple(indices))
        if isinstance(node, Sym) and node.name in self._templates:
            return Sym(name=f"{self._templates[node.name].base}_buf")
        if isinstance(node, Apply):
            args = tuple(self._lift(arg, own, past=past) for arg in node.args)
            changed = any(a is not b for a, b in zip(args, node.args, strict=True))
            return replace(node, args=args) if changed else node
        if isinstance(node, Reduce):
            # Inside the reduction a bound name no longer means the cell's own axis.
            bound = {variable for _, variable in node.bindings}
            inner = {axis: coord for axis, coord in own.items() if axis not in bound}
            body = self._lift(node.body, inner, past=past)
            return node if body is node.body else replace(node, body=body)
        if isinstance(node, HistoryOp):
            return replace(
                node,
                body=self._lift(node.body, own, past=True),
                options=tuple(
                    (key, self._lift(value, own, past=True))
                    for key, value in node.options
                ),
            )
        return node

    def lift_all(
        self, cells: Sequence[tuple[Expr, Mapping[str, str]]], axes: tuple[str, ...]
    ) -> Expr | None:
        """Find one expression that is right for every cell.

        Returns:
            The expression, or ``None`` if the cells differ.
        """
        first, coords = cells[0]
        if not self.names_cells(first):
            lifted = self.lift(first, coords, axes)
            same = all(
                expr is first or (not self.names_cells(expr) and expr == first)
                for expr, _ in cells
            )
            return lifted if same else None
        lifted = self.lift(first, coords, axes)
        # The last cell is the most likely to differ.
        if all(
            self.lift(expr, own, axes) == lifted for expr, own in reversed(cells[1:])
        ):
            return lifted
        # Every cell may read the same fixed cells.
        if all(expr is first or expr == first for expr, _ in cells):
            return self.lift(first, {}, axes)
        # They may read fixed cells next to their own.
        own = [{ax: at[ax] for ax in axes if ax in at} for _, at in cells]
        return self._lift_together([expr for expr, _ in cells], own)

    def _lift_together(
        self, nodes: Sequence[Expr], own: Sequence[Mapping[str, str]]
    ) -> Expr | None:
        """Compare the expressions of all cells position by position.

        In the first cell, its own coordinate and a fixed one can look the same. Only
        the other cells show which one is meant.

        Returns:
            The expression, or ``None`` if the cells differ.
        """
        first = nodes[0]
        if not any(self.names_cells(node) for node in nodes):
            same = all(node is first or node == first for node in nodes)
            return self._lift(first, {}, past=False) if same else None
        labels = [self._labels(node) for node in nodes]
        if any(labels):
            return self._lift_reference(nodes, labels, own)
        if not isinstance(first, Apply):
            return None
        calls = [node for node in nodes if isinstance(node, Apply)]
        if len(calls) < len(nodes) or any(
            (call.op, len(call.args)) != (first.op, len(first.args)) for call in calls
        ):
            return None
        args = []
        for position in range(len(first.args)):
            arg = self._lift_together([call.args[position] for call in calls], own)
            if arg is None:
                return None
            args.append(arg)
        return replace(first, args=tuple(args))

    def _lift_reference(
        self,
        nodes: Sequence[Expr],
        labels: Sequence[tuple[tuple[str, str], ...]],
        own: Sequence[Mapping[str, str]],
    ) -> Expr | None:
        """Tell for each axis of a reference if it is the cell's own or a fixed one.

        Returns:
            The reference, or ``None`` if the cells differ.
        """
        names = {
            self._templates[node.name].base if isinstance(node, Sym) else node.name
            for node in map(self._by_position, nodes)
            if isinstance(node, (Sym, Subscript))
        }
        axes = {tuple(axis for axis, _ in label) for label in labels}
        if len(names) != 1 or len(axes) != 1:
            return None
        indices: list[AxisIndex] = []
        for position, axis in enumerate(axes.pop()):
            coords = [label[position][1] for label in labels]
            # An axis can label one position only.
            used = any(index.axis == axis and index.coord is None for index in indices)
            if not used and all(
                at.get(axis) == coord for at, coord in zip(own, coords, strict=True)
            ):
                indices.append(AxisIndex(axis=axis, kind=AxisKind.FREE))
            elif len(set(coords)) == 1:
                indices.append(
                    AxisIndex(axis=axis, coord=coords[0], kind=AxisKind.COORD)
                )
            else:
                return None
        return Subscript(name=names.pop(), indices=tuple(indices))


def _try_ir_fast_path(  # ruff: ignore[too-many-arguments]
    lifted: Expr,
    *,
    target_axes: tuple[str, ...],
    name_to_template: Mapping[str, _BufferTemplate],
    axis_index: Mapping[str, Mapping[str, int]],
    reducible_axes: frozenset[str] = frozenset(),
    axis_weights: Mapping[str, tuple[float, ...]] | None = None,
    axis_coords: Mapping[str, tuple[str, ...]] | None = None,
    axis_types: Mapping[str, str] | None = None,
    shaped_param_axes: Mapping[str, tuple[str, ...]] | None = None,
    history_signals: HistorySignals | None = None,
) -> ast.Expression | None:
    """Lower an expression over indexed buffers to a vector AST.

    Returns:
        A complete ``ast.Expression`` whose body broadcasts to
        ``target_axes``, or ``None`` if the IR falls outside the v1
        lowering subset of :func:`lower_to_vector_ast`.
    """
    # Axis-less templates are 0-d buffers, bound like any other.
    buffer_axes = {tpl.base: tpl.axes for tpl in name_to_template.values()}
    if not buffer_axes:
        return None
    try:
        body = lower_to_vector_ast(
            lifted,
            target_axes=target_axes,
            buffer_axes=buffer_axes,
            axis_names=frozenset(axis_index.keys()),
            reducible_axes=reducible_axes,
            axis_weights=axis_weights,
            axis_coords=axis_coords,
            axis_types=axis_types,
            shaped_param_axes=shaped_param_axes,
            history_signals=history_signals,
        )
    except UnsupportedIRLoweringError:
        return None
    tree = ast.Expression(body=body)
    ast.fix_missing_locations(tree)
    return tree


_ARITH_OPS: dict[str, type[ast.operator]] = {
    "+": ast.Add,
    "-": ast.Sub,
    "*": ast.Mult,
    "/": ast.Div,
}


def _try_collapse_to_full_sum(
    expr_ir: Expr,
    *,
    name_to_template: Mapping[str, _BufferTemplate],
) -> ast.expr | None:
    """If ``expr_ir`` is a flat sum of ALL cells of one buffer, emit ``np.sum(buf)``.

    Walks a tree of binary/N-ary ``Apply("+", ...)`` nodes whose leaves are
    all ``Sym`` nodes.  If every leaf maps to the same templated buffer and
    the set of referenced cells exhausts the buffer's full cell list, emits a
    compact ``np.sum(buf)`` call instead of constructing per-cell subscripts.

    Returns:
        An ``ast.expr`` for ``np.sum(<base>_buf)`` on a full-coverage match,
        otherwise ``None``.
    """
    # Collect all leaf Sym names from the flat + chain.
    syms: list[str] = []
    stack: list[Expr] = [expr_ir]
    while stack:
        node = stack.pop()
        if isinstance(node, Apply) and node.op == "+" and len(node.args) >= 2:
            stack.extend(node.args)
        elif isinstance(node, Sym):
            syms.append(node.name)
        else:
            return None  # non-sum, non-sym leaf → not a simple flat sum
    if not syms:
        return None
    first_tpl = name_to_template.get(syms[0])
    if first_tpl is None or not first_tpl.axes:
        return None
    expected = set(first_tpl.expanded_names)
    if len(syms) != len(expected) or set(syms) != expected:
        return None
    # All cells of one buffer are referenced exactly once → np.sum(buf).
    return ast.Call(
        func=ast.Attribute(
            value=ast.Name(id="np", ctx=ast.Load()),
            attr="sum",
            ctx=ast.Load(),
        ),
        args=[ast.Name(id=f"{first_tpl.base}_buf", ctx=ast.Load())],
        keywords=[],
    )


def _lower_multicell_sym_ir_to_ast(  # ruff: ignore[complex-structure]
    expr_ir: Expr,
    *,
    name_to_template: Mapping[str, _BufferTemplate],
    axis_index: Mapping[str, Mapping[str, int]],
) -> ast.expr | None:
    """Lower a scalar IR expression that references expanded cell names.

    For scalar aliases composed of Add/Sub arithmetic over expanded state
    cell names (e.g. ``I__age_y__loc_a + I__age_y__loc_b + ...``), we
    can directly substitute each ``Sym(nm)`` with ``buf[i, j]`` using the
    integer indices from the template's coord_assignments.

    When all referenced cells belong to the same buffer and cover it fully,
    emits ``np.sum(buf)`` directly (via :func:`_try_collapse_to_full_sum`)
    rather than constructing per-cell subscript AST nodes.  For other
    arithmetic ``Apply('+'/'-')`` trees of ``Sym`` and ``Literal`` nodes,
    falls back to per-cell substitution.

    Returns:
        An ``ast.expr`` or ``None`` if any subnode cannot be lowered.
    """
    # Fast path: plain sum of all cells of one buffer → np.sum(buf).
    collapsed = _try_collapse_to_full_sum(expr_ir, name_to_template=name_to_template)
    if collapsed is not None:
        return collapsed

    def _cell(name: str) -> ast.expr | None:
        # Only the cells that are read: this runs once per unrolled cell.
        tpl = name_to_template.get(name)
        if tpl is None or not tpl.axes:
            return None
        coords = tpl.coord_assignments[tpl.expanded_names.index(name)]
        indices: list[ast.expr] = []
        for axis in tpl.axes:
            position = axis_index.get(axis, {}).get(coords.get(axis, ""))
            if position is None:
                return None
            indices.append(ast.Constant(value=position))
        return ast.Subscript(
            value=ast.Name(id=f"{tpl.base}_buf", ctx=ast.Load()),
            slice=indices[0]
            if len(indices) == 1
            else ast.Tuple(elts=indices, ctx=ast.Load()),
            ctx=ast.Load(),
        )

    def _lower(node: Expr) -> ast.expr | None:
        if isinstance(node, Sym):
            return _cell(node.name)
        if isinstance(node, Literal):
            return ast.Constant(value=node.value)
        if isinstance(node, Apply) and node.op in _ARITH_OPS and len(node.args) >= 2:
            result = _lower(node.args[0])
            if result is None:
                return None
            for arg in node.args[1:]:
                right = _lower(arg)
                if right is None:
                    return None
                result = ast.BinOp(left=result, op=_ARITH_OPS[node.op](), right=right)
            return result
        return None

    return _lower(expr_ir)


def _rewrite_cells_to_vector(  # ruff: ignore[too-many-arguments]
    forms: Sequence[Callable[[], Sequence[Expr | None]]],
    coords: Sequence[Mapping[str, str]],
    *,
    lifter: _CellLifter,
    target_axes: tuple[str, ...],
    name_to_template: Mapping[str, _BufferTemplate],
    axis_index: Mapping[str, Mapping[str, int]],
    reducible_axes: frozenset[str] = frozenset(),
    axis_weights: Mapping[str, tuple[float, ...]] | None = None,
    axis_coords: Mapping[str, tuple[str, ...]] | None = None,
    axis_types: Mapping[str, str] | None = None,
    shaped_param_axes: Mapping[str, tuple[str, ...]] | None = None,
) -> ast.Expression:
    """Lower the cells of a state or alias to one shaped buffer expression.

    ``forms`` build the expressions of the cells, in order of preference. A later
    form is built only if the earlier ones fail, because it can be much larger.

    Returns:
        An ``ast.Expression`` whose body evaluates to an array shaped per
        ``target_axes`` (or a scalar when ``target_axes`` is empty).

    Raises:
        ValueError: If the cells differ, or no form can be lowered.
    """
    known = len(lifter.signals.signals)
    for build in forms:
        exprs = [
            (expr, own)
            for expr, own in zip(build(), coords, strict=True)
            if expr is not None
        ]
        if len(exprs) != len(coords):
            continue
        # A scalar whose expression spans cells of one template (an explicit sum
        # such as ``I__age_y + I__age_o``) may collapse to ``np.sum(buf)``.
        if not target_axes and len(exprs) == 1 and lifter.names_cells(exprs[0][0]):
            body = _lower_multicell_sym_ir_to_ast(
                exprs[0][0], name_to_template=name_to_template, axis_index=axis_index
            )
            if body is not None:
                tree = ast.Expression(body=body)
                ast.fix_missing_locations(tree)
                return tree
        try:
            lifted = lifter.lift_all(exprs, target_axes)
        except UnsupportedIRLoweringError:
            continue
        if lifted is None:
            continue
        fast = _try_ir_fast_path(
            lifted,
            target_axes=target_axes,
            name_to_template=name_to_template,
            axis_index=axis_index,
            reducible_axes=reducible_axes,
            axis_weights=axis_weights,
            axis_coords=axis_coords,
            axis_types=axis_types,
            shaped_param_axes=shaped_param_axes,
            history_signals=lifter.signals,
        )
        if fast is not None:
            return fast
        lifter.signals.keep(known)
    msg = "the cells have different equations, or no form can be lowered"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Template-level CSE
# ---------------------------------------------------------------------------


def _try_cse_eq_plan(  # ruff: ignore[complex-structure, too-many-return-statements, too-many-branches, too-many-arguments]
    *,
    state_buffers: list[_BufferTemplate],
    rhs: NormalizedRhs,
    lifter: _CellLifter,
    name_to_template: Mapping[str, _BufferTemplate],
    axis_index: Mapping[str, Mapping[str, int]],
    reducible_axes: frozenset[str] = frozenset(),
    axis_weights: Mapping[str, tuple[float, ...]] | None = None,
    axis_coords: Mapping[str, tuple[str, ...]] | None = None,
    axis_types: Mapping[str, str] | None = None,
    shaped_param_axes: Mapping[str, tuple[str, ...]] | None = None,
    compile_expression: _ExpressionCompiler = _compile_vector_expr,
) -> tuple[tuple[tuple[str, _CompiledExpression], ...], list[_EqGroup]] | None:
    """Build equation groups via template-level CSE across all state templates.

    Lifts the IR of each state template into template form, which must be the
    same for all its cells, runs :func:`extract_common_subexpressions` across all
    lifted IRs to find shared sub-expressions (e.g. ``beta * S_buf *
    I_total_buf`` shared between the S and I equations of an SIR model), and
    compiles the resulting CSE bindings and rewritten equation codes.

    Requirements for CSE to apply:
    * At least two state templates (nothing to share in a single-template model).
    * All templates share the same ``axes`` tuple (so CSE temps have a single
      well-defined shape).
    * ``extract_common_subexpressions`` finds at least one common sub-expression
      with cost ≥ 2.

    Returns:
        ``(cse_codes, eq_groups)`` on success, or ``None`` if any guard fails
        or any lift/lower/compile step raises an error.  ``None`` causes the
        caller to fall back to the non-CSE :func:`_vectorize_template_equations`
        path.
    """
    if len(state_buffers) < 2:
        return None

    # All templates must share the same axes for CSE temps to have a
    # well-defined shape.  This is the common case in epidemic models where
    # all compartments are defined over the same (age x loc) grid.
    common_axes = state_buffers[0].axes
    if any(buf.axes != common_axes for buf in state_buffers[1:]):
        return None
    if not common_axes:
        return None

    buffer_axes = {tpl.base: tpl.axes for tpl in name_to_template.values() if tpl.axes}

    lowering_context = _LoweringContext(
        buffer_axes=buffer_axes,
        axis_names=frozenset(axis_index.keys()),
        reducible_axes=reducible_axes,
        axis_weights=axis_weights,
        axis_coords=axis_coords,
        axis_types=axis_types,
        shaped_param_axes=shaped_param_axes,
        compile_expression=compile_expression,
        signals=lifter.signals,
    )

    # One expression must be right for every cell of a template.
    # Prefer equations_ir_reduce (preserves Reduce helper structure) so that
    # lowering can emit np.sum() directly for apply_along terms.
    eq_ir_reduce = rhs.equations_ir_reduce
    eq_ir = rhs.equations_ir
    lifted_irs: list[Expr] = []
    for buf in state_buffers:
        cells: list[tuple[Expr, Mapping[str, str]]] = []
        for index, coords in enumerate(buf.coord_assignments, start=buf.offset):
            cell_ir: Expr | None = None
            if eq_ir_reduce and len(eq_ir_reduce) > index:
                cell_ir = eq_ir_reduce[index]
            if cell_ir is None and eq_ir and len(eq_ir) > index:
                cell_ir = eq_ir[index]
            if cell_ir is None:
                return None
            cells.append((cell_ir, coords))
        try:
            lifted = lifter.lift_all(cells, buf.axes)
        except UnsupportedIRLoweringError:
            return None
        if lifted is None:
            return None
        lifted_irs.append(lifted)

    # Reserve names that must not be used as CSE temp names.
    reserved: set[str] = {buf.base for buf in state_buffers}
    reserved.update(name_to_template)

    bindings, rewritten_irs = extract_common_subexpressions(
        lifted_irs, prefix="_cse", min_cost=2, reserved_names=reserved
    )
    if not bindings:
        return None  # No shared sub-expressions found — CSE is a no-op here.

    # A shared signal belongs to the first equation that reads it, so number the signals
    # in the order of the equations.
    known = len(lifter.signals.signals)
    for buf, lifted in zip(state_buffers, lifted_irs, strict=True):
        if any(isinstance(node, HistoryOp) for node in walk(lifted)):
            lifter.signals.scope = f"equation:{buf.offset}"
            _compile_ir_expr(
                lifted,
                target_axes=buf.axes,
                context=lowering_context,
                filename="<op_system_vec>",
            )

    # Compile CSE binding codes.  Each binding is computed once after alias
    # buffers are assembled; its result is added to the eval env under the
    # assigned name so rewritten equation codes can reference it by Sym.
    cse_codes_list = _compile_cse_bindings(
        bindings=bindings,
        common_axes=common_axes,
        context=lowering_context,
    )
    if cse_codes_list is None:
        lifter.signals.keep(known)
        return None

    eq_groups = _compile_cse_eq_groups(
        state_buffers=state_buffers,
        rewritten_irs=rewritten_irs,
        context=lowering_context,
    )
    if eq_groups is None:
        lifter.signals.keep(known)
        return None

    return tuple(cse_codes_list), eq_groups


def _vectorize_template_equations(  # ruff: ignore[complex-structure, too-many-arguments, too-many-locals]
    *,
    template: _BufferTemplate,
    lifter: _CellLifter,
    equations: Sequence[str],
    equations_ir_reduce: Sequence[Expr | None] | None = None,
    name_to_template: Mapping[str, _BufferTemplate],
    axis_index: Mapping[str, Mapping[str, int]],
    reducible_axes: frozenset[str] = frozenset(),
    axis_weights: Mapping[str, tuple[float, ...]] | None = None,
    axis_coords: Mapping[str, tuple[str, ...]] | None = None,
    axis_types: Mapping[str, str] | None = None,
    shaped_param_axes: Mapping[str, tuple[str, ...]] | None = None,
    compile_expression: _ExpressionCompiler = _compile_vector_expr,
) -> (
    tuple[
        tuple[_CompiledExpression, ...],
        tuple[str, ...],  # vec_axes
        tuple[int, ...],  # vec_shape
        tuple[str, ...],  # unroll_axes
        tuple[int, ...],  # unroll_shape
        tuple[int, ...],  # assembly_perm
    ]
    | None
):
    """Build shaped code object(s) for a state template's equations.

    Tries vectorized axis subsets in increasing complexity:
    1. All axes vectorized (no unrolling).
    2. Each single axis unrolled, all others vectorized — handles boundary
       conditions on one axis (e.g. the X compartment's ``imm`` axis).
    3. Pairs of axes unrolled (rare).
    Within each candidate subset, one expression must be right for all cells
    of an unroll bin.

    Returns:
        A tuple of ``(codes, vec_axes, vec_shape, unroll_axes,
        unroll_shape, assembly_perm)`` describing the chosen vectorization
        plan, or ``None`` if no candidate succeeds.
    """
    size = math.prod(template.shape) if template.shape else 1
    if size == 0 or template.offset + size > len(equations):
        return None
    cell_irs: Sequence[Expr | None] = (
        equations_ir_reduce[template.offset : template.offset + size]
        if equations_ir_reduce is not None
        and len(equations_ir_reduce) == len(equations)
        else [None] * size
    )
    n_axes = len(template.axes)

    # Enumerate candidate unroll-axis index subsets, smallest first.
    candidates: list[tuple[int, ...]] = []
    for k in range(n_axes + 1):
        candidates.extend(_comb(range(n_axes), k))

    # Strides for converting (axis-coord-index tuple) → flat cell index in
    # ``coord_assignments`` (template.axes order, last varies fastest).
    strides: list[int] = [0] * n_axes
    s = 1
    for i in range(n_axes - 1, -1, -1):
        strides[i] = s
        s *= template.shape[i]

    lifter.signals.scope = f"equation:{template.offset}"
    known = len(lifter.signals.signals)
    for unroll_idx in candidates:
        lifter.signals.keep(known)
        unroll_set = set(unroll_idx)
        vec_idx = tuple(i for i in range(n_axes) if i not in unroll_set)
        unroll_axes = tuple(template.axes[i] for i in unroll_idx)
        vec_axes = tuple(template.axes[i] for i in vec_idx)
        unroll_shape = tuple(template.shape[i] for i in unroll_idx)
        vec_shape = tuple(template.shape[i] for i in vec_idx)
        unroll_size = math.prod(unroll_shape) if unroll_shape else 1
        vec_strides = [strides[i] for i in vec_idx]

        # Iterate unroll bins in row-major over unroll_axes.
        codes: list[_CompiledExpression] = []
        ok = True
        for u in range(unroll_size):
            # Decode u into per-unroll-axis coord indices.
            u_coord_idx: list[int] = []
            rem = u
            for j in range(len(unroll_axes) - 1, -1, -1):
                u_coord_idx.insert(0, rem % unroll_shape[j])
                rem //= unroll_shape[j]
            # Compute the "base" flat index contribution from unroll axes.
            base_flat = 0
            for k_pos, ax_pos in enumerate(unroll_idx):
                base_flat += u_coord_idx[k_pos] * strides[ax_pos]

            # Cells of the bin, in row-major order over vec_axes.
            bin_cells = [
                base_flat + sum(map(mul, vec_coord, vec_strides))
                for vec_coord in product(*map(range, vec_shape))
            ]
            bin_irs = [cell_irs[index] for index in bin_cells]
            try:
                tree = _rewrite_cells_to_vector(
                    [bin_irs.copy],
                    [template.coord_assignments[index] for index in bin_cells],
                    lifter=lifter,
                    target_axes=vec_axes,
                    name_to_template=name_to_template,
                    axis_index=axis_index,
                    reducible_axes=reducible_axes,
                    axis_weights=axis_weights,
                    axis_coords=axis_coords,
                    axis_types=axis_types,
                    shaped_param_axes=shaped_param_axes,
                )
            except (ValueError, RuntimeError):
                ok = False
                break
            try:
                codes.append(compile_expression(tree, filename="<op_system_vec>"))
            except (ValueError, TypeError, SyntaxError):
                ok = False
                break
        if not ok:
            continue

        # Build assembly_perm: source axis order is unroll_axes + vec_axes,
        # target is template.axes. perm[i] = position-in-source of template.axes[i].
        source_order = list(unroll_axes) + list(vec_axes)
        source_pos = {a: i for i, a in enumerate(source_order)}
        assembly_perm = tuple(source_pos[a] for a in template.axes)
        return (
            tuple(codes),
            vec_axes,
            vec_shape,
            unroll_axes,
            unroll_shape,
            assembly_perm,
        )
    return None


# ---------------------------------------------------------------------------
# Plan construction
# ---------------------------------------------------------------------------


def build_vector_plan(
    rhs: NormalizedRhs,
    *,
    compile_expression: _ExpressionCompiler = _compile_vector_expr,
) -> _VectorPlan | None:
    """Try to build a vectorized plan for ``rhs``.

    Set the ``OP_SYSTEM_DEBUG_VECTOR_PLAN`` environment variable (e.g.
    ``OP_SYSTEM_DEBUG_VECTOR_PLAN=1``) to print a short bail reason to
    stderr whenever this function returns ``None``.  The reason is also
    available programmatically via :func:`last_vector_plan_bail_reason`.

    Returns:
        A ``_VectorPlan`` describing the vectorized layout, or ``None`` to
        signal that the spec is unsupported and the caller should fall back
        to the scalar engine.
    """
    _LAST_BAIL_REASON[0] = None
    return _build_vector_plan_inner(rhs, compile_expression=compile_expression)


def _build_vector_plan_inner(  # ruff: ignore[complex-structure, too-many-return-statements, too-many-branches, too-many-locals, too-many-statements]
    rhs: NormalizedRhs,
    *,
    compile_expression: _ExpressionCompiler,
) -> _VectorPlan | None:
    """Vectorized-plan construction body (see ``build_vector_plan``).

    Returns:
        A ``_VectorPlan`` describing the vectorized layout, or ``None`` to
        signal that the spec is unsupported and the caller should fall back
        to the scalar engine.
    """
    if not rhs.state_templates:
        _bail("no state templates")
        return None
    axes_meta = (rhs.meta.get("axes") if isinstance(rhs.meta, Mapping) else None) or []

    axes_pairs: list[tuple[str, list[str]]] = []
    reducible_axes_set: set[str] = set()
    axis_weights: dict[str, tuple[float, ...]] = {}
    axis_types: dict[str, str] = {}
    for ax in axes_meta:
        if not isinstance(ax, Mapping):
            _bail("axes meta contains non-Mapping entry")
            return None
        coords = ax.get("coords")
        if not coords:
            _bail(f"axis {ax.get('name')!r} has no coords")
            return None
        # Stringify coords to match the convention in
        # ``_templates.build_axis_lookup`` (and therefore the per-cell
        # ``coord_assignments`` carried by state templates). For categorical
        # axes coords are already strings; for continuous axes declared with
        # explicit numeric coords (e.g. ``[0.0, 5.0, ...]``) the unconverted
        # raw values would key ``axis_index`` by ``float`` while lookups use
        # ``str(float)``, causing a ``KeyError`` in downstream lowering.
        axes_pairs.append((ax["name"], [str(c) for c in coords]))
        ax_type = str(ax.get("type", "categorical")).strip().lower()
        axis_types[ax["name"]] = ax_type
        if ax_type in {"categorical", "ordinal"}:
            reducible_axes_set.add(ax["name"])
        deltas = ax.get("deltas")
        if deltas:
            axis_weights[ax["name"]] = tuple(float(d) for d in deltas)
    axis_index = {ax: {c: i for i, c in enumerate(coords)} for ax, coords in axes_pairs}
    axis_coords: dict[str, tuple[str, ...]] = {
        ax: tuple(coords) for ax, coords in axes_pairs
    }
    reducible_axes = frozenset(reducible_axes_set)

    state_buffers: list[_BufferTemplate] = []
    name_to_template: dict[str, _BufferTemplate] = {}
    for tpl in rhs.state_templates:
        buf = _BufferTemplate(
            base=tpl.base,
            axes=tpl.axes,
            shape=tpl.shape,
            expanded_names=tpl.expanded_names,
            coord_assignments=tpl.coord_assignments,
            offset=tpl.offset,
        )
        state_buffers.append(buf)
        for nm in tpl.expanded_names:
            name_to_template[nm] = buf

    # Guard: if aliases exist but alias_templates is not populated, fall back.
    if rhs.aliases and not rhs.alias_templates:
        _bail("rhs.aliases present but rhs.alias_templates is empty")
        return None
    alias_buffers: list[_BufferTemplate] = []
    for tpl in rhs.alias_templates:
        buf = _BufferTemplate(
            base=tpl.base,
            axes=tpl.axes,
            shape=tpl.shape,
            expanded_names=tpl.expanded_names,
            coord_assignments=tpl.coord_assignments,
            offset=0,
        )
        alias_buffers.append(buf)
        for nm in tpl.expanded_names:
            name_to_template[nm] = buf

    # Shaped-param buffer map: base name → axes tuple.
    # Used by _try_ir_fast_path (via lower_to_vector_ast).
    shaped_param_axes: dict[str, tuple[str, ...]] = {}
    for name, ax_tuple in rhs.shaped_params:
        ax_t = tuple(ax_tuple)
        if ax_t:
            shaped_param_axes[name] = ax_t

    # Vectorize aliases (in declaration order — best-effort dependency order).
    alias_codes: list[tuple[str, _CompiledExpression, tuple[int, ...]]] = []
    lifter = _CellLifter(
        name_to_template, parameter_axes=shaped_param_axes, axis_coords=axis_coords
    )

    def _build_alias_tree(buf: _BufferTemplate) -> ast.Expression:
        """Rewrite the cells of an alias into one expression.

        Returns:
            The expression.
        """
        names = buf.expanded_names
        return _rewrite_cells_to_vector(
            # The reduce-bearing IR keeps helper structure, so the typed lowering can
            # emit ``np.sum`` directly. The expanded IR is the fallback.
            [
                lambda: [rhs.aliases_ir_reduce.get(name) for name in names],
                lambda: [rhs.aliases_ir.get(name) for name in names],
            ],
            buf.coord_assignments,
            lifter=lifter,
            target_axes=buf.axes,
            name_to_template=name_to_template,
            axis_index=axis_index,
            reducible_axes=reducible_axes,
            axis_weights=axis_weights,
            axis_coords=axis_coords,
            axis_types=axis_types,
            shaped_param_axes=shaped_param_axes,
        )

    for buf in alias_buffers:
        lifter.signals.scope = f"alias:{buf.expanded_names[0]}"
        try:
            tree = _build_alias_tree(buf)
            code = compile_expression(tree, filename="<op_system_vec>")
        except (ValueError, RuntimeError, TypeError, SyntaxError) as exc:
            _bail(
                f"alias {buf.base!r}: rewrite/compile failed:"
                f" {type(exc).__name__}: {exc}"
            )
            return None
        alias_codes.append((buf.base, code, buf.shape))

    # Try template-level IR CSE: finds shared sub-expressions across all
    # state templates and compiles them once as plan-level temporaries.
    cse_codes: tuple[tuple[str, _CompiledExpression], ...] = ()
    cse_result = _try_cse_eq_plan(
        state_buffers=state_buffers,
        rhs=rhs,
        lifter=lifter,
        name_to_template=name_to_template,
        axis_index=axis_index,
        reducible_axes=reducible_axes,
        axis_weights=axis_weights,
        axis_coords=axis_coords,
        axis_types=axis_types,
        shaped_param_axes=shaped_param_axes,
        compile_expression=compile_expression,
    )

    if cse_result is not None:
        cse_codes, eq_groups = cse_result
    else:
        # Fall back to per-template vectorization without cross-template CSE.
        eq_groups = []
        for buf in state_buffers:
            result = _vectorize_template_equations(
                template=buf,
                lifter=lifter,
                equations=rhs.equations,
                equations_ir_reduce=rhs.equations_ir_reduce,
                name_to_template=name_to_template,
                axis_index=axis_index,
                reducible_axes=reducible_axes,
                axis_weights=axis_weights,
                axis_coords=axis_coords,
                axis_types=axis_types,
                shaped_param_axes=shaped_param_axes,
                compile_expression=compile_expression,
            )
            if result is None:
                _bail(
                    f"template {buf.base!r}: per-template vectorization failed"
                    " (no candidate unroll subset gave one expression per group of"
                    " cells)"
                )
                return None
            codes, vec_axes, vec_shape, unroll_axes, unroll_shape, assembly_perm = (
                result
            )
            eq_groups.append(
                _EqGroup(
                    base=buf.base,
                    codes=codes,
                    vec_axes=vec_axes,
                    vec_shape=vec_shape,
                    unroll_axes=unroll_axes,
                    unroll_shape=unroll_shape,
                    assembly_perm=assembly_perm,
                    full_shape=buf.shape,
                )
            )

    return _VectorPlan(
        state_templates=tuple(state_buffers),
        alias_templates=tuple(alias_buffers),
        param_templates=(),
        alias_codes=tuple(alias_codes),
        eq_groups=tuple(eq_groups),
        n_state=len(rhs.state_names),
        extra_param_buffers=tuple(
            (base, axes, tuple(len(axis_index[a]) for a in axes))
            for base, axes in shaped_param_axes.items()
        ),
        cse_codes=cse_codes,
        exact_shape_params=frozenset(rhs.meta.get("op_system_sparse_routing", {})),
        history_signals=lifter.signals.signals,
    )


# ---------------------------------------------------------------------------
# Runtime eval function
# ---------------------------------------------------------------------------


def make_vectorized_eval_fn(plan: _VectorPlan) -> EvalFn:  # ruff: ignore[complex-structure, too-many-statements]
    """Return a namespace-polymorphic ``eval_fn(t, y, **params)`` driven by ``plan``.

    The compiled function infers its array namespace from the input ``y``
    through :func:`array_api_compat.array_namespace` at call time, so a single eval_fn
    handles NumPy and JAX (and any other Array-API backend) without
    branching. Calling it with JAX arrays (or tracers) yields a JAX-native
    computation.
    """
    state_templates = plan.state_templates
    alias_codes = plan.alias_codes
    cse_codes = plan.cse_codes
    eq_groups = plan.eq_groups
    n_state = plan.n_state

    # Pre-compute param buffer assembly recipes: (base, expanded_names, shape)
    # — at eval time we stack the corresponding param values.
    param_recipes: list[tuple[str, tuple[str, ...], tuple[int, ...]]] = [
        (buf.base, buf.expanded_names, buf.shape)
        for buf in plan.param_templates
        if buf.axes
    ]
    # Extra shaped-param buffers (declared via ``rhs.shaped_params`` but with
    # no per-cell expanded names). Assembled from a caller-supplied array
    # passed under the bare base name.
    extra_param_buffers = plan.extra_param_buffers

    def eval_fn(t: object, y: object, **params: object) -> Float64Array:  # ruff: ignore[complex-structure, too-many-branches, too-many-locals, too-many-statements]
        xp = array_namespace(y)
        _check_numeric_dtype(xp, getattr(y, "dtype", None))
        y_arr = _validate_state_vector(y, n_state=n_state)
        y_idx = y_arr

        t_val: object = _asarray(t, xp)
        env: dict[str, object] = {"np": xp, "t": t_val}
        env.update(params)
        _bind_quadrature_weights(env, y_arr, xp)

        # Assemble templated param buffers from caller-supplied scalars
        # (one value per expanded name) or, as a convenience, from a
        # directly-supplied array passed under the buffer's base name.
        for base, names, shape in param_recipes:
            if all(n in params for n in names):
                vals = [params[n] for n in names]
                env[f"{base}_buf"] = xp.reshape(xp.asarray(vals), shape)
            elif base in params:
                bare = params[base]
                env[f"{base}_buf"] = xp.reshape(_asarray(bare, xp), shape)
            else:
                missing = next(n for n in names if n not in params)
                msg = (
                    f"missing param {missing!r} for templated buffer {base!r}"
                    f" (or supply {base!r} directly as a shape-{shape} array)"
                )
                raise ValueError(msg)

        # Assemble extra shaped-param buffers from caller-supplied arrays.
        for base, _axes, shape in extra_param_buffers:
            if base not in params:
                msg = f"missing shaped param {base!r}: supply as a shape-{shape} array"
                raise ValueError(msg)
            bare = _asarray(params[base], xp)
            if base in plan.exact_shape_params and tuple(bare.shape) != shape:
                msg = (
                    f"sparse edge parameter {base!r} requires exact shape {shape}, "
                    f"got {bare.shape}"
                )
                raise ValueError(msg)
            env[f"{base}_buf"] = xp.reshape(bare, shape)

        # Build state buffers via reshape on contiguous slices.
        for tpl in state_templates:
            size = math.prod(tpl.shape)
            slc = y_idx[tpl.offset : tpl.offset + size]
            env[f"{tpl.base}_buf"] = xp.reshape(slc, tpl.shape)
            # Stripped transition IR can refer to scalar states by bare name.
            env[tpl.base] = env[f"{tpl.base}_buf"]

        _bind_sum_state(env, tuple(tpl.base for tpl in state_templates), xp)

        # Eval alias buffers in declaration order.
        for base, code, shape in alias_codes:
            try:
                val = code(env)
            except (NameError, ValueError, TypeError, ArithmeticError) as exc:
                msg = f"alias {base!r} evaluation failed: {exc!r}"
                raise ValueError(msg) from exc
            if getattr(val, "dtype", None) is None:
                val = xp.asarray(val, dtype=getattr(y_arr, "dtype", None))
            if shape:
                val = _broadcast_buffer(xp, val, shape)
            env[f"{base}_buf"] = val
            # Also expose under the plain base name so that equation IR
            # lowered via the reduce path (which strips axis indices and
            # emits ``Sym(base)`` rather than ``Sym(base__loc_XX)``) can
            # reference the alias value as ``env[base]`` directly.
            env[base] = val

        # Eval plan-level CSE temporaries (shared sub-expressions extracted
        # across state templates).  Computed after alias buffers so that
        # expressions referencing alias buffers (e.g. I_total_buf) resolve.
        for name, code in cse_codes:
            try:
                val = code(env)
            except (NameError, ValueError, TypeError, ArithmeticError) as exc:
                msg = f"CSE temp {name!r} evaluation failed: {exc!r}"
                raise ValueError(msg) from exc
            env[name] = val

        # Eval per-template equation buffers and concatenate.
        pieces: list[object] = []
        for grp in eq_groups:
            bin_results: list[object] = []
            for code in grp.codes:
                try:
                    val = code(env)
                except (NameError, ValueError, TypeError, ArithmeticError) as exc:
                    msg = f"equation {grp.base!r} evaluation failed: {exc!r}"
                    raise ValueError(msg) from exc
                arr_value = (
                    val
                    if getattr(val, "dtype", None) is not None
                    else xp.asarray(val, dtype=getattr(y_arr, "dtype", None))
                )
                arr = _broadcast_buffer(xp, arr_value, grp.vec_shape)
                bin_results.append(arr)

            if not grp.unroll_axes:
                # Fully vectorized — single result already in template order.
                whole = bin_results[0]
            else:
                stacked = xp.reshape(
                    xp.stack(bin_results, axis=0),
                    grp.unroll_shape + grp.vec_shape,
                )
                whole = xp.permute_dims(stacked, grp.assembly_perm)
            pieces.append(xp.reshape(whole, (-1,)))

        return cast("Float64Array", xp.concat(pieces))

    return eval_fn


def make_pytree_eval_fn(plan: _VectorPlan) -> PytreeEvalFn:  # ruff: ignore[complex-structure, too-many-statements]
    """Return a namespace-polymorphic ``pytree_eval_fn(t, y_dict, **params)``.

    Like :func:`make_vectorized_eval_fn` but the state is passed and returned
    as a ``StateDict`` — a mapping from each state-template base name to an
    N-D shaped array with that template's natural shape.  This avoids the
    flatten/unflatten step at the numerical solver boundary and exposes the full
    tensor structure to JAX/XLA, enabling engines to exploit block-diagonal
    structure via ``jax.vmap`` over factorizable axes.

    The internal computation (alias eval, CSE, equation eval) is identical to
    the flat eval_fn; only the state I/O differs.
    """
    state_templates = plan.state_templates
    alias_codes = plan.alias_codes
    cse_codes = plan.cse_codes
    eq_groups = plan.eq_groups

    param_recipes: list[tuple[str, tuple[str, ...], tuple[int, ...]]] = [
        (buf.base, buf.expanded_names, buf.shape)
        for buf in plan.param_templates
        if buf.axes
    ]
    extra_param_buffers = plan.extra_param_buffers

    def pytree_eval_fn(  # ruff: ignore[complex-structure, too-many-branches, too-many-statements]
        t: object, y: StateDict, **params: object
    ) -> StateDict:
        # Obtain the array namespace from the first state value.
        first_val = y[state_templates[0].base]
        xp = array_namespace(first_val)
        _check_numeric_dtype(xp, getattr(first_val, "dtype", None))

        t_val: object = _asarray(t, xp)
        env: dict[str, object] = {"np": xp, "t": t_val}
        env.update(params)
        _bind_quadrature_weights(env, first_val, xp)

        # Assemble templated param buffers (identical to flat path).
        for base, names, shape in param_recipes:
            if all(n in params for n in names):
                vals = [params[n] for n in names]
                env[f"{base}_buf"] = xp.reshape(xp.asarray(vals), shape)
            elif base in params:
                bare = params[base]
                env[f"{base}_buf"] = xp.reshape(_asarray(bare, xp), shape)
            else:
                missing = next(n for n in names if n not in params)
                msg = (
                    f"missing param {missing!r} for templated buffer {base!r}"
                    f" (or supply {base!r} directly as a shape-{shape} array)"
                )
                raise ValueError(msg)

        # Assemble extra shaped-param buffers (identical to flat path).
        for base, _axes, shape in extra_param_buffers:
            if base not in params:
                msg = f"missing shaped param {base!r}: supply as a shape-{shape} array"
                raise ValueError(msg)
            bare = _asarray(params[base], xp)
            if base in plan.exact_shape_params and tuple(bare.shape) != shape:
                msg = (
                    f"sparse edge parameter {base!r} requires exact shape {shape}, "
                    f"got {bare.shape}"
                )
                raise ValueError(msg)
            env[f"{base}_buf"] = xp.reshape(bare, shape)

        # Build state buffers DIRECTLY from dict — no slice/reshape needed.
        for tpl in state_templates:
            env[f"{tpl.base}_buf"] = y[tpl.base]
            # Match the bare-name binding used by stripped transition IR.
            env[tpl.base] = y[tpl.base]

        _bind_sum_state(env, tuple(tpl.base for tpl in state_templates), xp)

        # Eval alias buffers (identical to flat path).
        for base, code, shape in alias_codes:
            try:
                val = code(env)
            except (NameError, ValueError, TypeError, ArithmeticError) as exc:
                msg = f"alias {base!r} evaluation failed: {exc!r}"
                raise ValueError(msg) from exc
            if getattr(val, "dtype", None) is None:
                val = xp.asarray(val, dtype=getattr(first_val, "dtype", None))
            if shape:
                val = _broadcast_buffer(xp, val, shape)
            env[f"{base}_buf"] = val
            # Also expose under the plain base name so that equation IR
            # lowered via the reduce path (which strips axis indices and
            # emits ``Sym(base)`` rather than ``Sym(base__loc_XX)``) can
            # reference the alias value as ``env[base]`` directly.
            env[base] = val

        # Eval CSE temporaries (identical to flat path).
        for name, code in cse_codes:
            try:
                val = code(env)
            except (NameError, ValueError, TypeError, ArithmeticError) as exc:
                msg = f"CSE temp {name!r} evaluation failed: {exc!r}"
                raise ValueError(msg) from exc
            env[name] = val

        # Eval per-template equation buffers; return as dict of shaped arrays.
        result: dict[str, object] = {}
        for grp in eq_groups:
            bin_results: list[object] = []
            for code in grp.codes:
                try:
                    val = code(env)
                except (NameError, ValueError, TypeError, ArithmeticError) as exc:
                    msg = f"equation {grp.base!r} evaluation failed: {exc!r}"
                    raise ValueError(msg) from exc
                arr_value = (
                    val
                    if getattr(val, "dtype", None) is not None
                    else xp.asarray(val, dtype=getattr(y[grp.base], "dtype", None))
                )
                arr = _broadcast_buffer(xp, arr_value, grp.vec_shape)
                bin_results.append(arr)

            if not grp.unroll_axes:
                whole = bin_results[0]
            else:
                stacked = xp.reshape(
                    xp.stack(bin_results, axis=0),
                    grp.unroll_shape + grp.vec_shape,
                )
                whole = xp.permute_dims(stacked, grp.assembly_perm)
            # Return the shaped array (no flatten) keyed by template base name.
            result[grp.base] = whole

        return cast("StateDict", result)

    return pytree_eval_fn


def _broadcast_buffer(
    xp: Any,  # ruff: ignore[any-type]
    value: object,
    shape: tuple[int, ...],
) -> object:
    """Keep matching NumPy buffers as readonly views without a general broadcast.

    Other shapes, NumPy subclasses and native namespaces retain their existing
    broadcast operation. The fast path neither mutates the source's flags nor
    permits a foreign NumPy parameter to bypass native namespace conversion.

    Returns:
        A native buffer with the requested shape and normal broadcast mutability.
    """
    if xp is _numpy_namespace and type(value) is np.ndarray and value.shape == shape:
        view = value.view()
        view.flags.writeable = False
        return view
    return xp.broadcast_to(value, shape)
