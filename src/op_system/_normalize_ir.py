"""op_system._normalize_ir.

IR-level normalization helpers: ``StateTemplate``, shaped-param scanning,
time-varying stripping, alias/equation IR builders, and string derivation.

All public entry points remain in ``_normalize.py``.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import re
    from collections.abc import Collection, Iterable

from op_system._axes import _normalize_bracket_key
from op_system._errors import InvalidExpressionError, InvalidRhsSpecError
from op_system._ir import Expr, Sym, free_symbols, parse_expr_to_ir, unparse_ir, walk
from op_system._ir_templates import (
    _detect_alias_cycle,
    _ExpandResultMemo,
    _InlineMemo,
    expand_inline_templates,
    inline_aliases,
    mark_fixed_coordinates,
)
from op_system._reduced_axes import bind_reduced_axes, template_layouts
from op_system._sum_values import coordinate_array_axis
from op_system._templates import (
    _INLINE_TEMPLATE_RE,
    PinnedToken,
    WildcardToken,
    _build_axis_positions,
    build_axis_lookup,
    expand_selector,
    parse_selector,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validate_bare_template_references(
    state_raw: Sequence[str],
    state_expanded: Sequence[str],
    expressions: Iterable[tuple[str, object]],
) -> None:
    """Reject unresolved bare state bases in raw expressions before expansion.

    Reuse the expression parser's cache and inspect each distinct raw body once;
    generated block symbols and indexed references remain valid.

    Raises:
        InvalidRhsSpecError: If a state template is referenced without its axes.
    """
    scalar_names = set(state_expanded)
    selectors = {}
    for declaration in state_raw:
        base, tokens = parse_selector(declaration)
        if tokens and base not in scalar_names:
            selectors[base] = f"{base}[{','.join(token.axis for token in tokens)}]"
    if not selectors:
        return
    checked: set[str] = set()
    old_limit = sys.getrecursionlimit()
    with _raise_recursion_limit(max(old_limit, 10_000), old_limit):
        for context, body in expressions:
            if not isinstance(body, str) or body in checked:
                continue
            checked.add(body)
            try:
                expression = parse_expr_to_ir(body, lower_helpers=True)
            except InvalidExpressionError:
                # Keep the existing stage-specific syntax error and context.
                continue
            for node in walk(expression):
                if isinstance(node, Sym) and node.name in selectors:
                    raise InvalidRhsSpecError(
                        detail=(
                            f"{context} references templated state {node.name!r} "
                            f"without its axes; write {selectors[node.name]}"
                        )
                    )


@contextlib.contextmanager
def _raise_recursion_limit(needed: int, old_limit: int) -> Iterator[None]:
    """Temporarily raise ``sys.setrecursionlimit`` to ``needed``."""
    if needed > old_limit:
        sys.setrecursionlimit(needed)
    try:
        yield
    finally:
        if needed > old_limit:
            sys.setrecursionlimit(old_limit)


# ---------------------------------------------------------------------------
# StateTemplate dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StateTemplate:
    """Structural record for a state template prior to scalar expansion.

    A spec like ``state: ["S[age, vax]"]`` over axes ``age`` (size 4) and
    ``vax`` (size 2) produces a single `StateTemplate` with `base="S"`,
    `axes=("age", "vax")`, `shape=(4, 2)`, and `expanded_names` listing the
    eight scalar state names in cartesian-product order (`age` outer,
    `vax` inner — matching `itertools.product` and the order used to expand
    the flat state vector).

    Non-templated entries (e.g. a bare ``"D"`` in `state`) are also reported
    as `StateTemplate` records with ``axes=()``, ``shape=()``, and a single
    `expanded_names = ("D",)` so consumers can iterate templates uniformly.

    Attributes:
        base: Compartment name without selector brackets (e.g. ``"S"``).
        axes: Wildcard axes in declaration order. Empty for scalar templates.
        shape: Per-axis sizes in `axes` order. Empty for scalar templates.
        expanded_names: Flat scalar state names, in cartesian-product order
            over `axes` (consistent with `state_names`).
        coord_assignments: For each entry in `expanded_names`, the
            ``axis -> coord`` mapping. Empty dict for scalar templates.
        offset: Index of `expanded_names[0]` within the parent
            `NormalizedRhs.state_names` tuple (i.e. where this template's
            slice starts in the flat state vector).
    """

    base: str
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    expanded_names: tuple[str, ...]
    coord_assignments: tuple[Mapping[str, str], ...]
    offset: int


# ---------------------------------------------------------------------------
# Shaped-param constants and helpers
# ---------------------------------------------------------------------------

_SHAPED_PARAM_BUILTIN_NAMES: frozenset[str] = frozenset({
    "np",
    "t",
    "sum_state",
    "sum_prefix",
})


def _scan_shaped_param_refs(  # ruff: ignore[complex-structure, too-many-branches]
    expressions: Iterable[str],
    *,
    name_blocklist: set[str],
    axis_lookup: Mapping[str, list[str]],
) -> dict[str, tuple[str, ...]]:
    """Scan expressions for shaped-parameter references.

    Returns:
        Mapping from base name to its registered axes tuple.

    Raises:
        InvalidRhsSpecError: If a name is referenced with inconsistent axes.
    """
    result: dict[str, tuple[str, ...]] = {}
    for expr in expressions:
        if not expr:
            continue
        for match in _INLINE_TEMPLATE_RE.finditer(expr):
            base = match.group(1)
            if base in name_blocklist or base in _SHAPED_PARAM_BUILTIN_NAMES:
                continue
            inner = match.group(2)
            parts = [p.strip() for p in inner.split(",")]
            if not parts:
                continue
            axes: list[str] = []
            valid = True
            for p in parts:
                if not p:
                    valid = False
                    break
                if ":" in p:
                    ax_name, _, _ = p.partition(":")
                    ax_name = ax_name.strip()
                elif "=" in p:
                    ax_name, _, _ = p.partition("=")
                    ax_name = ax_name.strip()
                else:
                    ax_name = p
                if ax_name not in axis_lookup:
                    valid = False
                    break
                axes.append(ax_name)
            if not valid:
                continue
            axes_tuple = tuple(axes)
            if base in result:
                if result[base] != axes_tuple:
                    raise InvalidRhsSpecError(
                        detail=(
                            f"shaped parameter {base!r} referenced with "
                            f"inconsistent axes: {result[base]} vs {axes_tuple}"
                        )
                    )
            else:
                result[base] = axes_tuple
    return result


def _resolve_time_axis_name(spec: Mapping[str, Any]) -> str:
    """Return the configured time-axis name (default ``"time"``).

    Raises:
        InvalidRhsSpecError: If ``time_axis`` is present but not a non-empty
            string.
    """
    raw = spec.get("time_axis", "time")
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidRhsSpecError(
            detail="time_axis must be a non-empty identifier string"
        )
    return raw.strip()


def _reject_legacy_time_varying_field(spec: Mapping[str, Any]) -> None:
    """Raise a migration-friendly error if the legacy ``time_varying`` field is present.

    Raises:
        InvalidRhsSpecError: If ``spec`` contains a ``time_varying`` key.
    """
    if "time_varying" in spec:
        raise InvalidRhsSpecError(
            detail=(
                "the top-level 'time_varying' field has been removed; declare "
                "time-varying parameters implicitly by subscripting them with "
                "the configured time axis (default 'time'), e.g. "
                "'beta[time, age]'."
            )
        )


def _partition_time_varying_shaped(
    shaped_params: Mapping[str, tuple[str, ...]],
    *,
    time_axis_name: str,
    axis_lookup: Mapping[str, list[str]],
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Split shaped-parameter axes into non-time-varying and time-varying.

    Returns:
        Pair ``(shaped_reduced, time_varying_full)``.

    Raises:
        InvalidRhsSpecError: If a parameter declares the time axis but the
            axis itself was not declared in the spec's ``axes`` block.
    """
    shaped_reduced: dict[str, tuple[str, ...]] = {}
    time_varying_full: dict[str, tuple[str, ...]] = {}
    for name, axes in shaped_params.items():
        # The values of the time coordinates do not change with time.
        if time_axis_name not in axes or coordinate_array_axis(name) is not None:
            shaped_reduced[name] = axes
            continue
        if time_axis_name not in axis_lookup:
            raise InvalidRhsSpecError(
                detail=(
                    f"parameter {name!r} is subscripted with the time axis "
                    f"{time_axis_name!r} but no such axis is declared in 'axes'"
                )
            )
        reduced = tuple(ax for ax in axes if ax != time_axis_name)
        shaped_reduced[name] = reduced
        time_varying_full[name] = axes
    return shaped_reduced, time_varying_full


def _strip_time_axis_in_expr(
    expr: str,
    *,
    tv_full_axes: Mapping[str, tuple[str, ...]],
    time_axis_name: str,
) -> str:
    """Rewrite ``name[time, age]`` → ``name[age]`` (or bare ``name``) in ``expr``.

    Returns:
        The rewritten expression.
    """
    if not tv_full_axes or not expr:
        return expr

    def _rewrite(match: re.Match[str]) -> str:
        base = match.group(1)
        full = tv_full_axes.get(base)
        if full is None:
            return match.group(0)
        parts = tuple(p.strip() for p in match.group(2).split(","))
        # ``axis:alias`` subscripts match on the axis part.
        if tuple(p.split(":", 1)[0].strip() for p in parts) != full:
            return match.group(0)
        reduced = tuple(p for p in parts if p != time_axis_name)
        if not reduced:
            return base
        return f"{base}[{', '.join(reduced)}]"

    return _INLINE_TEMPLATE_RE.sub(_rewrite, expr)


def _strip_time_axis_in_mapping(
    mapping: dict[str, Any],
    *,
    tv_full_axes: Mapping[str, tuple[str, ...]],
    time_axis_name: str,
) -> None:
    """In-place rewrite of all string values in ``mapping``.

    Delegates to :func:`_strip_time_axis_in_expr` for each value.
    """
    if not tv_full_axes:
        return
    for key, value in list(mapping.items()):
        if isinstance(value, str):
            mapping[key] = _strip_time_axis_in_expr(
                value, tv_full_axes=tv_full_axes, time_axis_name=time_axis_name
            )


# ---------------------------------------------------------------------------
# Template expansion helpers
# ---------------------------------------------------------------------------


def _expand_state_templates(
    state_raw: list[str],
    *,
    axes: list[dict[str, Any]],
) -> tuple[list[str], dict[str, list[tuple[str, dict[str, str]]]]]:
    """Expand state templates with categorical axes into concrete names.

    Returns:
        A tuple of ``(expanded_state_names, template_map)``.
    """
    axis_lookup = build_axis_lookup(axes)
    expanded: list[str] = []
    template_map: dict[str, list[tuple[str, dict[str, str]]]] = {}

    for entry in state_raw:
        base, tokens = parse_selector(entry)
        results = expand_selector(
            entry, axis_lookup=axis_lookup, context=f"state entry {entry!r}"
        )
        if not tokens:
            expanded.append(base)
        else:
            wildcards = [t for t in tokens if isinstance(t, WildcardToken)]
            if wildcards:
                template_key = f"{base}[{','.join(wt.axis for wt in wildcards)}]"
            else:
                pinned = (t for t in tokens if isinstance(t, PinnedToken))
                template_key = (
                    f"{base}[{','.join(f'{t.axis}={t.coord}' for t in pinned)}]"
                )
            template_map[template_key] = results
            for name, _ in results:
                expanded.append(name)

    return expanded, template_map


def _build_state_templates(
    state_raw: list[str],
    *,
    axes: list[dict[str, Any]],
    state_template_map: Mapping[str, list[tuple[str, dict[str, str]]]],
    state_expanded: list[str],
) -> tuple[StateTemplate, ...]:
    """Build per-template structural records aligned with `state_expanded`.

    Returns:
        Tuple of `StateTemplate`, one per entry in `state_raw`, in order.
    """
    axis_size = {ax["name"]: len(ax.get("coords", ())) for ax in axes}
    name_to_idx = {n: i for i, n in enumerate(state_expanded)}
    templates: list[StateTemplate] = []
    for entry in state_raw:
        base, tokens = parse_selector(entry)
        wildcards = [t for t in tokens if isinstance(t, WildcardToken)]
        pinned = [t for t in tokens if isinstance(t, PinnedToken)]
        if wildcards:
            template_key = f"{base}[{','.join(wt.axis for wt in wildcards)}]"
            results = state_template_map.get(template_key, [])
            ax_names = tuple(wt.axis for wt in wildcards)
            shape = tuple(axis_size[a] for a in ax_names)
            expanded_names = tuple(name for name, _ in results)
            coords = tuple(dict(coord_map) for _, coord_map in results)
            offset = name_to_idx[expanded_names[0]] if expanded_names else 0
            templates.append(
                StateTemplate(
                    base=base,
                    axes=ax_names,
                    shape=shape,
                    expanded_names=expanded_names,
                    coord_assignments=coords,
                    offset=offset,
                )
            )
        elif pinned:
            template_key = f"{base}[{','.join(f'{t.axis}={t.coord}' for t in pinned)}]"
            results = state_template_map.get(template_key, [])
            for scalar_name, coord_map in results:
                templates.append(
                    StateTemplate(
                        base=base,
                        axes=(),
                        shape=(),
                        expanded_names=(scalar_name,),
                        coord_assignments=(dict(coord_map),),
                        offset=name_to_idx[scalar_name],
                    )
                )
        else:
            templates.append(
                StateTemplate(
                    base=base,
                    axes=(),
                    shape=(),
                    expanded_names=(base,),
                    coord_assignments=({},),
                    offset=name_to_idx[base],
                )
            )
    return tuple(templates)


def _build_alias_templates(
    aliases_raw: Mapping[str, Any],
    *,
    axes: list[dict[str, Any]],
    alias_template_map: Mapping[str, list[tuple[str, dict[str, str]]]],
) -> tuple[StateTemplate, ...]:
    """Build per-template structural records for alias names.

    Returns:
        Tuple of :class:`StateTemplate`, one per unique alias template base,
        in declaration order.
    """
    axis_size = {ax["name"]: len(ax.get("coords", ())) for ax in axes}
    templates: list[StateTemplate] = []
    seen: set[str] = set()
    for raw_name in aliases_raw:
        canonical_name = _normalize_bracket_key(raw_name)
        if canonical_name in alias_template_map:
            base, tokens = parse_selector(raw_name)
            wildcards = [t for t in tokens if isinstance(t, WildcardToken)]
            if wildcards:
                ax_names = tuple(wt.axis for wt in wildcards)
                tpl_key = f"{base}[{','.join(ax_names)}]"
                if tpl_key in seen:
                    continue
                seen.add(tpl_key)
                shape = tuple(axis_size.get(a, 0) for a in ax_names)
                results = alias_template_map[canonical_name]
                templates.append(
                    StateTemplate(
                        base=base,
                        axes=ax_names,
                        shape=shape,
                        expanded_names=tuple(name for name, _ in results),
                        coord_assignments=tuple(
                            dict(coord_map) for _, coord_map in results
                        ),
                        offset=0,
                    )
                )
            else:
                for expanded_name, coord_map in alias_template_map[canonical_name]:
                    if expanded_name in seen:
                        continue
                    seen.add(expanded_name)
                    templates.append(
                        StateTemplate(
                            # Aliases for single coordinates, such as ``f[age=y]`` and
                            # ``f[age=o]``, are separate buffers.
                            base=expanded_name,
                            axes=(),
                            shape=(),
                            expanded_names=(expanded_name,),
                            coord_assignments=(dict(coord_map),),
                            offset=0,
                        )
                    )
        else:
            if raw_name in seen:
                continue
            seen.add(raw_name)
            templates.append(
                StateTemplate(
                    base=raw_name,
                    axes=(),
                    shape=(),
                    expanded_names=(raw_name,),
                    coord_assignments=({},),
                    offset=0,
                )
            )
    return tuple(templates)


# ---------------------------------------------------------------------------
# Alias and equation IR builders
# ---------------------------------------------------------------------------


def _build_aliases_ir(
    aliases: Mapping[str, str],
    *,
    lower_helpers: bool = False,
) -> dict[str, Expr]:
    """Parse each alias body to IR and inline alias-to-alias references.

    Returns:
        Mapping from alias name to its (fully inlined) IR expression.
    """
    old_limit = sys.getrecursionlimit()
    needed = max(old_limit, 10_000)
    with _raise_recursion_limit(needed, old_limit):
        parsed: dict[str, Expr] = {}
        for name, body in aliases.items():
            parsed[name] = parse_expr_to_ir(body, lower_helpers=lower_helpers)
        memo = _InlineMemo()
        cycle_validated = False
        try:
            cycle = _detect_alias_cycle(parsed, memo=memo)
            cycle_validated = cycle is None
        except (ValueError, RecursionError):
            cycle_validated = False
        inlined: dict[str, Expr] = {}
        for name, expr in parsed.items():
            try:
                inlined[name] = inline_aliases(
                    expr,
                    parsed,
                    memo=memo,
                    skip_cycle_check=cycle_validated,
                )
            except (ValueError, RecursionError):
                inlined[name] = expr
        return inlined


def _build_equations_ir(
    equations: tuple[str, ...],
    aliases_ir: Mapping[str, Expr] | None = None,
    *,
    lower_helpers: bool = False,
) -> tuple[Expr | None, ...]:
    """Parse each equation RHS to IR, optionally inlining alias references.

    Returns:
        Tuple of IR expressions aligned positionally with ``equations``.
    """
    old_limit = sys.getrecursionlimit()
    needed = max(old_limit, 10_000)
    with _raise_recursion_limit(needed, old_limit):
        memo = _InlineMemo()
        cycle_validated = False
        if aliases_ir:
            try:
                cycle = _detect_alias_cycle(aliases_ir, memo=memo)
                cycle_validated = cycle is None
            except (ValueError, RecursionError):
                cycle_validated = False
        out: list[Expr] = []
        for eq in equations:
            expr = parse_expr_to_ir(eq, lower_helpers=lower_helpers)
            if aliases_ir is None:
                out.append(expr)
                continue
            try:
                out.append(
                    inline_aliases(
                        expr,
                        aliases_ir,
                        memo=memo,
                        skip_cycle_check=cycle_validated,
                    )
                )
            except (ValueError, RecursionError):
                out.append(expr)
        return tuple(out)


def _alias_stem(canonical_name: str) -> str:
    """Return the bare name portion of a canonical alias key.

    Raw-IR ``Sym``/``Subscript`` nodes carry only the bare identifier
    (e.g. ``Subscript(name='k', ...)`` for ``k[age]``), so the canonical
    bracket-key ``'k[age]'`` cannot be matched directly against IR
    ``.name`` attributes. Strip everything from the first ``[`` to get
    the stem used for reference detection.
    """
    idx = canonical_name.find("[")
    return canonical_name if idx < 0 else canonical_name[:idx]


def _collect_template_refs(
    node: Expr, names: set[str], alias_stems: frozenset[str]
) -> None:
    """Collect alias stems referenced by ``node`` into ``names``.

    Walks the raw (pre-expansion) IR looking for ``Sym``/``Subscript``
    nodes whose bare name matches an alias stem. Used by
    :func:`_build_aliases_ir_from_raw` to detect cross-alias references
    cheaply at the template level (one walk per canonical alias) so that
    the per-cell ``_inline_all`` pass can be skipped when no alias body
    references another. Matching on stems is intentionally conservative:
    a raw Sym/Subscript with the same bare name as some alias is treated
    as a possible cross-reference even when its axis assignment would
    not actually resolve to that alias - this only disables the
    short-circuit (forcing the existing inline pass to run) and is
    always safe. Skipping unnecessary inlining avoids traversing all
    O(n_cells) expanded bodies on large continuum specifications.
    """
    # Local import to avoid module-level cycles.
    from op_system._ir import Apply, Reduce, Subscript, Sym  # ruff: ignore[import-outside-top-level]

    stack: list[Expr] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (Sym, Subscript)):
            if cur.name in alias_stems:
                names.add(cur.name)
        elif isinstance(cur, Apply):
            stack.extend(cur.args)
        elif isinstance(cur, Reduce):
            stack.append(cur.body)


def _wildcard_axes(selector: str) -> list[str]:
    """Return the axes that a declared name such as ``S[age, loc=a]`` runs over."""
    _, tokens = parse_selector(selector)
    return [token.axis for token in tokens if isinstance(token, WildcardToken)]


def _parse_alias_body(  # ruff: ignore[too-many-arguments]
    raw_name: str,
    expr_str: object,
    *,
    axes: list[dict[str, Any]],
    shaped: Mapping[str, tuple[str, ...]],
    ax_lookup: Mapping[str, list[str]],
    alias_template_map: Mapping[str, Sequence[tuple[str, Mapping[str, str]]]],
    reduce_parsed: dict[str, Expr],
    full_parsed: dict[str, Callable[[], Expr]],
    layouts: Mapping[str, tuple[str, ...]],
    template_refs: dict[str, set[str]] | None = None,
    alias_stems: frozenset[str] | None = None,
) -> None:
    """Parse and expand one alias entry into ``reduce_parsed``/``full_parsed``.

    Splits the per-alias work out of :func:`_build_aliases_ir_from_raw` so
    that function stays under Ruff's local-variable budget. The template
    expansion logic (shared Reduce-expanded body + per-coord pin) is
    documented inline below.

    Raises:
        InvalidRhsSpecError: If ``expr_str`` is empty or fails to parse.
    """
    from op_system._ir_expand import expand_reduce_pointwise  # ruff: ignore[import-outside-top-level]

    canonical_name = _normalize_bracket_key(raw_name)
    expr_s = expr_str.strip() if isinstance(expr_str, str) else ""
    if not expr_s:
        raise InvalidRhsSpecError(
            detail=f"aliases[{raw_name!r}] must be a non-empty string"
        )
    try:
        ir_raw = parse_expr_to_ir(expr_s, lower_helpers=True)
    except Exception as exc:
        raise InvalidRhsSpecError(
            detail=f"aliases[{raw_name!r}] has invalid expression: {exc}"
        ) from exc
    cells = alias_template_map.get(canonical_name, ())
    cell_axes = frozenset(axis for _, assignment in cells for axis in assignment)
    ir_raw = bind_reduced_axes(
        ir_raw,
        result_axes=_wildcard_axes(canonical_name),
        cell_axes=cell_axes,
        layouts=layouts,
        axis_coords=ax_lookup,
    )

    if template_refs is not None and alias_stems is not None:
        refs: set[str] = set()
        _collect_template_refs(ir_raw, refs, alias_stems)
        template_refs[canonical_name] = refs

    if canonical_name not in alias_template_map:
        reduce_parsed[raw_name] = ir_raw
        scalar = expand_reduce_pointwise(
            ir_raw, axes=list(axes), shaped_params=shaped, axis_coords=ax_lookup
        )
        full_parsed[raw_name] = lambda: scalar
        return

    # Build the Reduce-expanded body ONCE. Its only unresolved positions are the
    # LHS free-axis ``AxisIndex(coord=None)`` slots, also those next to a reduced
    # index, as in ``K[age, age:a0]``. The per-coord pin step below
    # collapses those slots via a cheap walk through
    # :func:`expand_inline_templates`, replacing the previous
    # O(coords * reduce-enumeration) cost with
    # O(reduce-enumeration + coords * pin). For the COVID19_USA
    # continuum (21 age coords * a 6500-node alias body) this is the
    # dominant build cost (issue #145).
    ir_full_root = expand_reduce_pointwise(
        ir_raw,
        axes=list(axes),
        shaped_params=shaped,
        open_axes=cell_axes,
        axis_coords=ax_lookup,
    )
    ir_full_root = mark_fixed_coordinates(ir_full_root, ax_lookup)
    # Shared per-subtree free-axes caches: each per-coord pin call would
    # otherwise re-walk the full body even though most subtrees never
    # reference the pinning axis. The memo lets
    # ``expand_inline_templates`` short-circuit unaffected subtrees on
    # every call except the first (issue #145).
    #
    # Result caches: when a multi-axis alias has LHS axes that appear in
    # DISJOINT parts of the body (e.g. ``foi[age, loc]`` where ``age``
    # drives a heavy 21-term sum and ``loc`` only touches ``r0_loc[loc]``),
    # expanding with the FULL assignment rebuilds the heavy subtree once
    # per cell even though its result depends only on ``age``.  By
    # projecting each subtree's cache key onto its actual free axes,
    # ``_expand_result_memo`` returns the cached object for the heavy
    # subtree on every loc-variant of the same age value, reducing
    # O(n_age * n_loc * body_size) allocations to O(n_age * body_size)
    # (issue #147).
    fa_raw_memo: dict[int, frozenset[str]] = {}
    fa_full_memo: dict[int, frozenset[str]] = {}
    fa_raw_result_memo: _ExpandResultMemo = {}
    fa_full_result_memo: _ExpandResultMemo = {}
    ax_positions = _build_axis_positions(ax_lookup)
    for expanded_name, assignment in cells:
        reduce_parsed[expanded_name] = expand_inline_templates(
            ir_raw,
            assignment=assignment,
            shaped_params=shaped,
            axis_positions=ax_positions,
            _free_axes_memo=fa_raw_memo,
            _expand_result_memo=fa_raw_result_memo,
        )
        # Spelling out every cell can cost far more than the rest of
        # normalization, and the vectorized path reads none of them.
        full_parsed[expanded_name] = partial(
            expand_inline_templates,
            ir_full_root,
            assignment=assignment,
            shaped_params=shaped,
            axis_positions=ax_positions,
            _free_axes_memo=fa_full_memo,
            _expand_result_memo=fa_full_result_memo,
        )


def _refs_are_acyclic(refs: Mapping[str, Collection[str]]) -> bool:
    """Return whether no name refers to itself, directly or through others."""
    try:
        tuple(TopologicalSorter(refs).static_order())
    except CycleError:
        return False
    return True


class _LazyAliases(Mapping[str, Expr]):
    """Alias bodies by cell name, each built when it is first read."""

    __slots__ = ("_build", "_cells", "acyclic")

    def __init__(
        self, build: Mapping[str, Callable[[], Expr]], *, acyclic: bool
    ) -> None:
        self._build = build
        self._cells: dict[str, Expr] = {}
        self.acyclic = acyclic
        """Whether the aliases are known not to refer to each other in a circle."""

    def __getitem__(self, name: str) -> Expr:
        if name not in self._cells:
            build = self._build[name]
            old_limit = sys.getrecursionlimit()
            with _raise_recursion_limit(max(old_limit, 10_000), old_limit):
                self._cells[name] = build()
        return self._cells[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._build)

    def __len__(self) -> int:
        return len(self._build)

    def __contains__(self, name: object) -> bool:
        return name in self._build

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (dict, (dict(self),))

    def inlined(self) -> _LazyAliases:
        """Return the same aliases without references to each other."""
        memo = _InlineMemo()
        cycle_ok = self.acyclic
        if not cycle_ok:
            # Single cells of one alias may refer to each other without a circle.
            with contextlib.suppress(ValueError, RecursionError):
                cycle_ok = _detect_alias_cycle(self, memo=memo) is None
        if not cycle_ok:
            return self
        result_memo: dict[int, Expr] = {}

        def build(name: str) -> Expr:
            expr = self[name]
            try:
                return inline_aliases(
                    expr,
                    self,
                    memo=memo,
                    skip_cycle_check=cycle_ok,
                    result_memo=result_memo,
                )
            except (ValueError, RecursionError):
                return expr

        return _LazyAliases(
            {name: partial(build, name) for name in self}, acyclic=self.acyclic
        )


def _build_aliases_ir_from_raw(  # ruff: ignore[too-many-locals]
    aliases_raw: Mapping[str, str],
    *,
    axes: list[dict[str, Any]],
    shaped_params: Mapping[str, tuple[str, ...]] | None = None,
    axis_lookup: Mapping[str, list[str]] | None = None,
    state_axes: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[
    _LazyAliases,
    dict[str, Expr],
    dict[str, list[tuple[str, dict[str, str]]]],
]:
    """Build alias IR directly from raw (pre-expansion) strings.

    Returns:
        ``(aliases_ir, aliases_ir_reduce, alias_template_map)``.
    """
    shaped = shaped_params or {}
    ax_lookup = dict(axis_lookup or {})

    _, alias_template_map = _expand_state_templates(list(aliases_raw.keys()), axes=axes)

    layouts = {**(state_axes or {}), **template_layouts(alias_template_map)}
    reduce_parsed: dict[str, Expr] = {}
    full_parsed: dict[str, Callable[[], Expr]] = {}
    # Collect cross-alias reference set at the raw (pre-expansion) IR
    # level. Each alias body is walked once here, regardless of how
    # many cells the LHS template expands into. If no body references
    # another alias by canonical name, the per-cell ``_inline_all``
    # pass is a guaranteed no-op and can be skipped entirely - on the
    # COVID19_USA continuum hierarchical specs that pass turned into
    # the dominant cost (it walked ~600k unique IR nodes across 5000+
    # ``foi`` cells just to confirm there was nothing to inline) and
    # OOM'd the build. Issue #147 (followup).
    alias_stems = frozenset(
        _alias_stem(_normalize_bracket_key(raw_name)) for raw_name in aliases_raw
    )
    template_refs: dict[str, set[str]] = {}
    old_limit = sys.getrecursionlimit()
    needed = max(old_limit, 10_000)
    with _raise_recursion_limit(needed, old_limit):
        for raw_name, expr_str in aliases_raw.items():
            _parse_alias_body(
                raw_name,
                expr_str,
                axes=axes,
                shaped=shaped,
                ax_lookup=ax_lookup,
                alias_template_map=alias_template_map,
                reduce_parsed=reduce_parsed,
                full_parsed=full_parsed,
                layouts=layouts,
                template_refs=template_refs,
                alias_stems=alias_stems,
            )

        # Aliases whose declarations do not refer to each other in a circle have no
        # circle between their cells either.
        stem_refs: dict[str, set[str]] = {}
        for name, refs in template_refs.items():
            stem_refs.setdefault(_alias_stem(name), set()).update(refs)
        acyclic = _refs_are_acyclic(stem_refs)
        full_cells = _LazyAliases(full_parsed, acyclic=acyclic)
        has_cross_refs = any(stem_refs.values())

        def _inline_all(parsed: dict[str, Expr], *, cycle_ok: bool) -> dict[str, Expr]:
            memo = _InlineMemo()
            # ``result_memo`` keyed on ``id(expr)`` lets ``inline_aliases``
            # share the final substituted IR across alias entries that pass
            # the same sub-IR object (e.g. the 21 per-age expansions of one
            # templated alias share many internal Subscript subtrees by
            # identity after ``expand_inline_templates``). Issue #145.
            result_memo: dict[int, Expr] = {}
            inlined: dict[str, Expr] = {}
            for name, expr in parsed.items():
                try:
                    inlined[name] = inline_aliases(
                        expr,
                        parsed,
                        memo=memo,
                        skip_cycle_check=cycle_ok,
                        result_memo=result_memo,
                    )
                except (ValueError, RecursionError):
                    inlined[name] = expr
            return inlined

        # Cycle topology between aliases depends only on the alias names a body
        # references, not on the coordinate substitutions performed by
        # ``expand_inline_templates`` / ``expand_reduce_pointwise``. Detect the
        # cycle once on the cheaper ``reduce_parsed`` map (which preserves the
        # ``Reduce`` aggregator nodes verbatim) and reuse the result when
        # inlining the larger ``full_parsed`` bodies. This avoids walking the
        # 6500-node continuum alias bodies twice (issue #145).
        cycle_memo = _InlineMemo()
        cycle_ok = False
        with contextlib.suppress(ValueError, RecursionError):
            cycle_ok = (
                acyclic or _detect_alias_cycle(reduce_parsed, memo=cycle_memo) is None
            )

        if not has_cross_refs:
            # No alias body references another alias - the per-cell
            # ``_inline_all`` pass would be a no-op but would still walk
            # every cell body via ``free_symbols`` to prove it. Skip it.
            # Issue #147 (followup).
            return (full_cells, reduce_parsed, alias_template_map)

        return (
            full_cells.inlined(),
            _inline_all(reduce_parsed, cycle_ok=cycle_ok),
            alias_template_map,
        )


def _lookup_cell_expr(
    cell: str,
    equations_map: Mapping[str, Any],
    cell_templates: Mapping[str, str],
) -> str:
    """Return the raw equation string for *cell*.

    Args:
        cell: Expanded state cell name.
        equations_map: Raw ``equations`` block, keyed by cell or template.
        cell_templates: Expanded cell name to the first template key in
            ``equations_map`` that expands to it. Built once per spec, so
            each lookup is constant time rather than a scan of every
            template's variants.

    Raises:
        InvalidRhsSpecError: If the cell has no equation or its body is not a
            non-empty string.
    """
    key = cell if cell in equations_map else cell_templates.get(cell)
    if key is None:
        raise InvalidRhsSpecError(detail=f"Missing equation for state {cell!r}")
    raw = equations_map[key]
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidRhsSpecError(
            detail=f"equations[{key!r}] must be a non-empty string"
        )
    return raw.strip()


def _build_equations_ir_from_raw(  # ruff: ignore[too-many-arguments, too-many-locals]
    *,
    state_expanded: Sequence[str],
    equations_map: Mapping[str, Any],
    template_map: Mapping[str, Sequence[tuple[str, Mapping[str, str]]]],
    axes: Sequence[Mapping[str, Any]],
    shaped_params: Mapping[str, tuple[str, ...]],
    axis_lookup: Mapping[str, Sequence[str]],
    aliases_ir: Mapping[str, Expr] | None = None,
) -> tuple[
    Sequence[Expr | None],
    tuple[Expr | None, ...],
    set[str],
]:
    """Build per-cell equation IR directly from raw spec expressions.

    The pointwise-expanded IR is returned as a lazy sequence; see
    ``_LazyCells``.

    Returns:
        ``(equations_ir, equations_ir_reduce, all_syms)``
    """
    cell_to_assignment: dict[str, dict[str, str]] = {}
    cell_templates: dict[str, str] = {}
    for template_key, variants in template_map.items():
        has_equation = template_key in equations_map
        for cell, asgmt in variants:
            cell_to_assignment[cell] = dict(asgmt)
            if has_equation:
                cell_templates.setdefault(cell, template_key)

    cell_to_expr = {
        cell: _lookup_cell_expr(cell, equations_map, cell_templates)
        for cell in state_expanded
    }
    axis_positions = _build_axis_positions(axis_lookup)

    alias_memo = _InlineMemo()
    alias_cycle_ok = False
    if isinstance(aliases_ir, _LazyAliases) and aliases_ir.acyclic:
        alias_cycle_ok = True
    elif aliases_ir:
        with contextlib.suppress(ValueError, RecursionError):
            alias_cycle_ok = _detect_alias_cycle(aliases_ir, memo=alias_memo) is None

    out_reduce: list[Expr | None] = []
    assignments: list[dict[str, str]] = []
    first_of_template: dict[str, int] = {}
    all_syms: set[str] = set()
    fs_memo: dict[int, frozenset[str]] = {}
    old_limit = sys.getrecursionlimit()
    needed = max(old_limit, 10_000)
    layouts = template_layouts(template_map)
    bound: dict[tuple[str, str | None, frozenset[str]], Expr] = {}
    with _raise_recursion_limit(needed, old_limit):
        for index, cell in enumerate(state_expanded):
            raw_expr = cell_to_expr[cell]
            assignment = cell_to_assignment.get(cell, {})
            bound_key = (raw_expr, cell_templates.get(cell), frozenset(assignment))
            if bound_key not in bound:
                bound[bound_key] = bind_reduced_axes(
                    parse_expr_to_ir(raw_expr, lower_helpers=True),
                    result_axes=_wildcard_axes(cell_templates.get(cell, "")),
                    cell_axes=assignment,
                    layouts=layouts,
                    axis_coords=axis_lookup,
                )
            ir = bound[bound_key]
            ir_tmpl = expand_inline_templates(
                ir,
                assignment=assignment,
                shaped_params=shaped_params,
                axis_positions=axis_positions,
            )
            out_reduce.append(ir_tmpl)
            assignments.append(dict(assignment))
            all_syms |= free_symbols(ir_tmpl, memo=fs_memo)
            first_of_template.setdefault(str(raw_expr), index)
    expander = _CellExpander(
        axes=list(axes),
        shaped_params=shaped_params,
        axis_coords=dict(axis_lookup),
        aliases_ir=aliases_ir,
        alias_memo=alias_memo,
        alias_cycle_ok=alias_cycle_ok,
        assignments=assignments,
    )
    full = _LazyCells(tuple(out_reduce), expander)
    # Expand the first cell of each distinct raw expression eagerly so
    # template-level errors still surface during normalization; every
    # other cell is expanded only when a consumer (the scalar fallback,
    # block stripping, or a vectorizer probe) reads it.
    for index in first_of_template.values():
        _ = full[index]
    return full, tuple(out_reduce), all_syms


class _CellExpander:
    """Expand one cell's reduce-form IR to pointwise IR with aliases inlined."""

    __slots__ = (
        "_alias_cycle_ok",
        "_alias_memo",
        "_aliases_ir",
        "_assignments",
        "_axes",
        "_axis_coords",
        "_shaped_params",
    )

    def __init__(  # ruff: ignore[too-many-arguments]
        self,
        *,
        axes: list[Mapping[str, Any]],
        shaped_params: Mapping[str, tuple[str, ...]],
        axis_coords: dict[str, Sequence[str]],
        aliases_ir: Mapping[str, Expr] | None,
        alias_memo: Any,  # ruff: ignore[any-type]
        alias_cycle_ok: bool,
        assignments: list[dict[str, str]],
    ) -> None:
        self._axes = axes
        self._shaped_params = shaped_params
        self._axis_coords = axis_coords
        self._aliases_ir = aliases_ir
        self._alias_memo = alias_memo
        self._alias_cycle_ok = alias_cycle_ok
        self._assignments = assignments

    def __call__(self, index: int, reduce_ir: Expr | None) -> Expr | None:
        from op_system._ir_expand import expand_reduce_pointwise  # ruff: ignore[import-outside-top-level]

        if reduce_ir is None:
            return None
        old_limit = sys.getrecursionlimit()
        with _raise_recursion_limit(max(old_limit, 10_000), old_limit):
            expanded = expand_reduce_pointwise(
                reduce_ir,
                axes=self._axes,
                shaped_params=self._shaped_params,
                lhs_assignment=self._assignments[index],
                axis_coords=self._axis_coords,
            )
            if not self._aliases_ir:
                return expanded
            try:
                return inline_aliases(
                    expanded,
                    self._aliases_ir,
                    memo=self._alias_memo,
                    skip_cycle_check=self._alias_cycle_ok,
                )
            except (ValueError, RecursionError):
                return expanded


class _ParentItem:
    """Build a view's item by reading the parent's (memoized) item."""

    __slots__ = ("_parent",)

    def __init__(self, parent: _LazyCells) -> None:
        self._parent = parent

    def __call__(self, _index: int, parent_index: int) -> Any:  # ruff: ignore[any-type]
        return self._parent[parent_index]


class _LazyCells(Sequence[Any]):
    """Tuple-like sequence whose items are built on first access.

    Normalization used to expand every cell's reductions and render every
    cell's string eagerly, which dominates normalization time for large
    axes even though the vectorized path reads only a few cells.
    Items are memoized; equality, hashing, and pickling behave like the
    materialized tuple (pickling returns a plain tuple).
    """

    __slots__ = ("_build", "_cache", "_sources")

    def __init__(self, sources: tuple[Any, ...], build: Any) -> None:  # ruff: ignore[any-type]
        self._sources = sources
        self._build = build
        self._cache: dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self._sources)

    def _item(self, index: int) -> Any:  # ruff: ignore[any-type]
        if index not in self._cache:
            self._cache[index] = self._build(index, self._sources[index])
        return self._cache[index]

    def __getitem__(self, index: Any) -> Any:  # ruff: ignore[any-type]
        if isinstance(index, slice):
            positions = tuple(range(*index.indices(len(self))))
            return _LazyCells(positions, _ParentItem(self))
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            msg = "lazy cell index out of range"
            raise IndexError(msg)
        return self._item(position)

    def __iter__(self) -> Iterator[Any]:
        return (self._item(i) for i in range(len(self)))

    def materialize(self) -> tuple[Any, ...]:
        """Return every item as a tuple, building any not yet built."""
        return tuple(self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (_LazyCells, tuple, list)):
            return self.materialize() == tuple(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.materialize())

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (tuple, (self.materialize(),))

    def __repr__(self) -> str:
        return f"_LazyCells(len={len(self)}, built={len(self._cache)})"


# ---------------------------------------------------------------------------
# String derivation from IR
# ---------------------------------------------------------------------------


class _UnparseCell:
    """Render one cell's IR to its equation string."""

    __slots__ = ("_memo",)

    def __init__(self, memo: dict[tuple[int, int, bool], str]) -> None:
        self._memo = memo

    def __call__(self, index: int, ir: Expr | None) -> str:
        if ir is None:
            raise InvalidRhsSpecError(
                detail=f"equations[{index}] is missing typed IR during rendering"
            )
        old_limit = sys.getrecursionlimit()
        with _raise_recursion_limit(max(old_limit, 10_000), old_limit):
            try:
                return unparse_ir(ir, _memo=self._memo)
            except (ValueError, RecursionError) as exc:
                raise InvalidRhsSpecError(
                    detail=f"equations[{index}] could not be rendered from typed IR"
                ) from exc


def _derive_equation_strings_lazy(
    equations_ir: Sequence[Expr | None],
    *,
    _unparse_memo: dict[tuple[int, int, bool], str] | None = None,
) -> _LazyCells:
    """Return equation strings rendered on first access (see ``_LazyCells``).

    Raises:
        InvalidRhsSpecError: If any equation IR is missing.
    """
    sources = tuple(equations_ir) if not isinstance(equations_ir, _LazyCells) else None
    if sources is not None:
        for idx, ir in enumerate(sources):
            if ir is None:
                raise InvalidRhsSpecError(
                    detail=f"equations[{idx}] is missing typed IR during rendering"
                )
        return _LazyCells(sources, _UnparseCell(_unparse_memo or {}))
    return _LazyCells(
        tuple(range(len(equations_ir))),
        _LazyUnparse(equations_ir, _UnparseCell(_unparse_memo or {})),
    )


class _LazyUnparse:
    """Render cell ``index`` of a lazy IR sequence, expanding it on demand."""

    __slots__ = ("_ir", "_unparse")

    def __init__(self, ir: Sequence[Expr | None], unparse: _UnparseCell) -> None:
        self._ir = ir
        self._unparse = unparse

    def __call__(self, index: int, _source: int) -> str:
        return self._unparse(index, self._ir[index])


def _derive_equation_strings(
    equations_ir: tuple[Expr | None, ...],
    *,
    _unparse_memo: dict[tuple[int, int, bool], str] | None = None,
) -> tuple[str, ...]:
    """Render each equation's RHS directly from typed IR.

    Args:
        equations_ir: Tuple of equation IR expressions.
        _unparse_memo: Optional identity-keyed cache to share with
            other ``unparse_ir`` calls (e.g. alias-body rendering).
            When omitted, a fresh dict is used internally.

    Returns:
        Tuple of equation strings aligned with ``equations_ir``.

    Raises:
        InvalidRhsSpecError: If any equation IR is missing or cannot be
            rendered back to source.
    """
    old_limit = sys.getrecursionlimit()
    needed = max(old_limit, 10_000)
    with _raise_recursion_limit(needed, old_limit):
        # Identity-keyed memo so rendering shared sub-IR (e.g. one
        # template's synthesized ``synth_to`` / ``synth_neg`` IR object
        # installed into every cell's equation; issue #145) runs once
        # rather than once per cell.
        unparse_memo: dict[tuple[int, int, bool], str] = (
            _unparse_memo if _unparse_memo is not None else {}
        )
        rendered: list[str] = []
        for idx, ir in enumerate(equations_ir):
            if ir is None:
                raise InvalidRhsSpecError(
                    detail=f"equations[{idx}] is missing typed IR during rendering"
                )
            try:
                rendered.append(unparse_ir(ir, _memo=unparse_memo))
            except (ValueError, RecursionError) as exc:
                raise InvalidRhsSpecError(
                    detail=f"equations[{idx}] could not be rendered from typed IR"
                ) from exc
        return tuple(rendered)


def _derive_alias_strings(
    aliases_ir: Mapping[str, Expr],
    alias_order: Iterable[str],
    *,
    _unparse_memo: dict[tuple[int, int, bool], str] | None = None,
) -> Mapping[str, str]:
    """Return a lazy ``Mapping[str, str]`` of alias source for each cell.

    Args:
        aliases_ir: Mapping of alias name to typed IR body.
        alias_order: Iterable of alias names defining output order.
        _unparse_memo: Optional identity-keyed cache shared across
            multiple ``unparse_ir`` calls so substructure repeated
            across alias bodies (e.g. coord-pinned copies of the same
            template body) is rendered once.

    Returns:
        Lazy mapping; each value is rendered on first ``__getitem__``.
        Eagerly materializing strings for every cell can allocate thousands
        of large unused bodies on continuum hierarchical specifications.
        The vectorized eval-fn ignores the string
        bodies; only the string-based fallback in ``_make_eval_fn`` pulls
        values, and it does so only for the cells it actually evaluates.

    Raises:
        InvalidRhsSpecError: If an alias IR entry is missing (raised at
            iteration time, not on first access).
    """
    order: tuple[str, ...] = tuple(alias_order)
    for name in order:
        if name not in aliases_ir:
            raise InvalidRhsSpecError(
                detail=f"alias {name!r} is missing typed IR during rendering"
            )
    return _LazyAliasStrings(aliases_ir, order, _unparse_memo)


class _LazyAliasStrings(Mapping[str, str]):
    """Mapping[str, str] that calls ``unparse_ir`` on demand per key.

    Stores rendered strings in an internal cache so repeated lookups are
    O(1). Subtrees repeated across alias bodies are stringified once, by a memo that
    is keyed by ``id``: every expression in it has to live as long as the mapping.
    """

    __slots__ = ("_cache", "_ir", "_memo", "_order")

    def __init__(
        self,
        aliases_ir: Mapping[str, Expr],
        order: tuple[str, ...],
        unparse_memo: dict[tuple[int, int, bool], str] | None,
    ) -> None:
        self._ir = aliases_ir
        self._order = order
        self._memo: dict[tuple[int, int, bool], str] = (
            unparse_memo if unparse_memo is not None else {}
        )
        self._cache: dict[str, str] = {}

    def __getitem__(self, key: str) -> str:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        ir = self._ir.get(key)
        if ir is None:
            raise KeyError(key)
        old_limit = sys.getrecursionlimit()
        needed = max(old_limit, 10_000)
        with _raise_recursion_limit(needed, old_limit):
            try:
                rendered = unparse_ir(ir, _memo=self._memo)
            except (ValueError, RecursionError) as exc:
                raise InvalidRhsSpecError(
                    detail=f"alias {key!r} could not be rendered from typed IR"
                ) from exc
        self._cache[key] = rendered
        return rendered

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # A copy has other expressions, so the memo does not apply to it.
        return (type(self), (self._ir, self._order, None))

    def __iter__(self) -> Iterator[str]:
        return iter(self._order)

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._ir
