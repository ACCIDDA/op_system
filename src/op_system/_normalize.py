"""op_system._normalize.

Core normalization entry points for op_system RHS specifications.

Public entry points:

- ``normalize_rhs``:             dispatch to expr or transitions normalizer
- ``normalize_expr_rhs``:        normalize an ``expr``-kind spec
- ``normalize_transitions_rhs``: normalize a ``transitions``-kind spec

The large helper subsystems have been extracted into dedicated modules:

- :mod:`op_system._normalize_ir`: :class:`StateTemplate`, shaped-param
  scanning, time-varying stripping, alias/equation IR builders, string
  derivation.
- :mod:`op_system._normalize_kernels`: kernel, operator, state-axes, and
  apply_along normalization.
- :mod:`op_system._normalize_initial_state`: ``initial_state`` block
  expansion.
- :mod:`op_system._normalize_chains`: chain helper and coord-shift expansion.

The public types and functions are re-exported from ``specs.py`` for backward
compatibility.
"""

from __future__ import annotations

import contextlib
import re
import sys
from collections.abc import Mapping as _MappingABC
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import chain, product
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pydantic import ValidationError

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence

    from op_system.models import ExprSpec, TransitionsSpec

from op_system._axes import _normalize_axes, _normalize_bracket_key
from op_system._default_axes import apply_default_axes
from op_system._deferred import Deferred, TransitionRecord
from op_system._errors import InvalidRhsSpecError, UnsupportedFeatureError
from op_system._gauge_declarations import _normalize_gauges
from op_system._helpers import (
    _ensure_mapping,
    _ensure_str_dict,
    _ensure_str_list,
    _sorted_unique,
)
from op_system._impulses import _normalize_impulses
from op_system._infer_reactants import REACTANTS_AUTO
from op_system._ir import (
    Apply,
    AxisIndex,
    Expr,
    Literal,
    Reduce,
    Subscript,
    Sym,
    free_symbols,
    iter_subscripts,
    parse_expr_to_ir,
    unparse_ir,
    walk,
)
from op_system._ir_templates import (
    _free_axes_in,
    _InlineMemo,
    expand_inline_templates,
    inline_aliases,
)
from op_system._model_tools import error_text, known_fields
from op_system._normalize_chains import (
    COORD_SHIFT_KEY,
    ORIGIN_KEY,
    _apply_coord_shifts,
    _apply_expr_chains,
    _apply_transition_chains,
    _AxisShift,
    _discover_coord_shift_constants,
    _hoist_coord_shift_rates,
    coord_shift_constant_names,
)
from op_system._normalize_initial_state import _maybe_attach_initial_state
from op_system._normalize_ir import (
    _SHAPED_PARAM_BUILTIN_NAMES,
    StateTemplate,
    _build_alias_templates,
    _build_aliases_ir_from_raw,
    _build_equations_ir_from_raw,
    _build_state_templates,
    _derive_alias_strings,
    _derive_equation_strings_lazy,
    _expand_state_templates,
    _LazyCells,
    _partition_time_varying_shaped,
    _reject_legacy_time_varying_field,
    _resolve_time_axis_name,
    _scan_shaped_param_refs,
    _strip_time_axis_in_expr,
    _strip_time_axis_in_mapping,
    _validate_bare_template_references,
)
from op_system._normalize_kernels import (
    _normalize_kernels,
    _normalize_operators,
    _normalize_state_axes,
)
from op_system._observables import _normalize_observables, _ObservableIR
from op_system._parameter_meta import _parameter_declaration_metadata
from op_system._reactions import (
    ReactionArtifactIR,
    ReactionGap,
    _apply_axis_substitution,
    build_reaction_artifacts_ir,
    check_reactant_selector,
    offdiag_constant_name,
    routing_offdiag_axis,
)
from op_system._reduced_axes import (
    bind_flow_axes,
    bind_reduced_axes,
    template_layouts,
    transition_axes,
)
from op_system._scientific_meta import _state_declaration_metadata
from op_system._sparse_routing import _lower_sparse_routing
from op_system._spec_keys import spec_kind, warn_unknown_keys
from op_system._sum_values import CoordinateValues
from op_system._templates import (
    PinnedToken,
    WildcardToken,
    _apply_template_substitutions,
    _build_axis_positions,
    _extract_placeholders_from_expr,
    _prepare_template_substitutions,
    _PreparedSubstitutions,
    build_axis_lookup,
    parse_selector,
    render_selector,
)
from op_system._time import _normalize_time_metadata
from op_system._transition_models import Transition
from op_system.models import as_mapping

__all__ = [
    "ExprRhs",
    "NormalizedRhs",
    "StateTemplate",
    "TransitionsRhs",
    "normalize_expr_rhs",
    "normalize_rhs",
    "normalize_transitions_rhs",
]


# ---------------------------------------------------------------------------
# Normalized RHS representation (backend-facing public type)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _RhsBase:
    """Shared fields for all normalized-RHS kinds.  Not part of the public API.

    Use :data:`NormalizedRhs`, :class:`ExprRhs`, or :class:`TransitionsRhs`
    instead.
    """

    state_names: tuple[str, ...]
    # Per-cell sequences may be lazy (built on first access; #88). They
    # index, iterate, compare, and pickle like tuples.
    equations: Sequence[str]
    aliases: Mapping[str, str]
    param_names: tuple[str, ...]
    all_symbols: frozenset[str]
    meta: Mapping[str, Any]
    state_templates: tuple[StateTemplate, ...] = ()
    shaped_params: tuple[tuple[str, tuple[str, ...]], ...] = ()
    time_varying_params: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # Post-expansion, alias-inlined IR (Reduce nodes expanded).
    # Used by the scalar compile path (``compile.py._make_eval_fn``).
    aliases_ir: Mapping[str, Expr] = field(default_factory=dict)
    equations_ir: Sequence[Expr | None] = ()
    # Reduce-bearing IR (Reduce nodes preserved).
    # Used by the vector compile path (``_vectorize.py``).
    aliases_ir_reduce: Mapping[str, Expr] = field(default_factory=dict)
    equations_ir_reduce: Sequence[Expr | None] = ()
    alias_templates: tuple[StateTemplate, ...] = ()

    @property
    def observables_ir(self) -> tuple[_ObservableIR, ...]:
        """Compact observable IR in metadata, preserving legacy dataclass slots."""
        return cast(
            "tuple[_ObservableIR, ...]", self.meta.get("op_system_observables_ir", ())
        )


@dataclass(frozen=True, slots=True)
class ExprRhs(_RhsBase):
    """Normalized RHS for ``kind="expr"`` specs (explicit d(state)/dt equations).

    Produced by :func:`normalize_expr_rhs`.  Use :data:`NormalizedRhs` as the
    union type when you need to accept both kinds.
    """


@dataclass(frozen=True, slots=True)
class TransitionsRhs(_RhsBase):
    """Normalized RHS for ``kind="transitions"`` specs (per-capita hazard diagram).

    Produced by :func:`normalize_transitions_rhs`.  Use :data:`NormalizedRhs`
    as the union type when you need to accept both kinds.
    """

    #: Per-named-transition reaction artifacts (propensity IR + axis
    #: bookkeeping), built independently of the summed per-state
    #: ``equations``/``equations_ir`` -- see :mod:`op_system._reactions`.
    #: Only in-scope named transitions are present; see that module's
    #: docstring for exactly which transitions are included.
    reactions_ir: tuple[ReactionArtifactIR, ...] = ()
    #: Transitions omitted from ``reactions_ir``, with reasons. Compilation
    #: appends any artifact it cannot compile (see ``CompiledRhs.reaction_gaps``).
    reaction_gaps_ir: tuple[ReactionGap, ...] = ()


#: Discriminated union of the two normalized-RHS kinds.
#:
#: Use ``isinstance(rhs, ExprRhs)`` / ``isinstance(rhs, TransitionsRhs)`` to
#: dispatch, rather than the legacy ``rhs.kind == "expr"`` string check.
NormalizedRhs = ExprRhs | TransitionsRhs

_RhsT = TypeVar("_RhsT", ExprRhs, TransitionsRhs)


def _finish_observables(rhs: _RhsT, spec: Mapping[str, Any]) -> _RhsT:
    """Attach independent observable dependencies and parameter annotations.

    Returns:
        The same RHS variant without altering equation parameter requirements.
    """
    observables = _normalize_observables(spec.get("observables"), rhs=rhs)
    observable_meta = dict(rhs.meta)
    if observables:
        observable_meta["op_system_observables_ir"] = observables
    impulses = _normalize_impulses(
        spec.get("impulses"), rhs=replace(rhs, meta=observable_meta)
    )
    known_names = (
        set(rhs.param_names)
        | set(dict(rhs.shaped_params))
        | set(dict(rhs.time_varying_params))
    )
    known_names.update(
        name for observable in observables for name, _ in observable.parameter_axes
    )
    known_names.update(
        name
        for event in impulses
        for update in event.updates
        for name, _ in update.observable.parameter_axes
    )
    metadata = observable_meta
    if impulses:
        metadata["op_system_impulses_ir"] = impulses
        metadata["impulse_times"] = tuple(event.time for event in impulses)
        metadata["impulse_convention"] = "right-continuous"
    metadata.update(
        _parameter_declaration_metadata(
            spec.get("parameters"),
            known_names=known_names
            - set(metadata.get("op_system_synth_constants", {})),
        )
    )
    if observables:
        metadata["op_system_observables_ir"] = observables
    gauges = _normalize_gauges(
        spec.get("gauges"),
        states={t.base for t in rhs.state_templates},
        parameters=known_names - set(metadata.get("op_system_synth_constants", {})),
    )
    if gauges:
        metadata["op_system_gauge_declarations"] = gauges
    return replace(rhs, meta=metadata)


# ---------------------------------------------------------------------------
# Small shared validators
# ---------------------------------------------------------------------------


_MISSING_TRANSITION_FIELDS = {
    ("to",): "must be a non-empty string",
    ("rate",): "must be a non-empty string",
    ("reactants", "state"): "must be a non-empty string",
    ("reactants", "order"): "must be a positive integer",
}


def _read_transition(tr_map: Mapping[str, Any], *, where: str) -> Transition:
    """Apply the transition model to the keys that it reads.

    A dictionary must leave out an unused ``name`` or ``reactants``, and give
    reactants as a list. The model alone also takes ``None`` and a tuple.

    Args:
        tr_map: Transition, possibly generated by another entry.
        where: Place of the original entry in the specification.

    Returns:
        The validated transition.

    Raises:
        InvalidRhsSpecError: If a field is invalid.
    """
    if "name" in tr_map and tr_map["name"] is None:
        raise InvalidRhsSpecError(detail=f"{where}.name must be a non-empty string")
    if "reactants" in tr_map and not isinstance(tr_map["reactants"], (str, list)):
        raise InvalidRhsSpecError(
            detail=f"{where}.reactants must be a list or {REACTANTS_AUTO!r}"
        )
    try:
        return Transition.model_validate(known_fields(dict(tr_map), Transition))
    except ValidationError as exc:
        detail = error_text(exc, where=where, missing=_MISSING_TRANSITION_FIELDS)
        raise InvalidRhsSpecError(detail=detail) from exc


# ---------------------------------------------------------------------------
# Common meta normalization
# ---------------------------------------------------------------------------


def _get_meta_field(spec: Mapping[str, Any], key: str) -> object:
    """Look up a field inside an optional nested ``meta`` block.

    Returns:
        The field value, or ``None`` if *meta* is absent or the key is missing.
    """
    meta_block = spec.get("meta")
    if meta_block is None:
        return None
    return _ensure_mapping(meta_block, name="meta").get(key)


def _normalize_common_meta(
    spec: Mapping[str, Any],
    *,
    axis_names: set[str],
    state_set: set[str] | None,
    operator_states: Sequence[str] = (),
    axes: list[dict[str, Any]] | None = None,
) -> tuple[
    dict[str, str],
    dict[str, tuple[str, ...]],
    list[dict[str, Any]],
    object,
]:
    """Normalize aliases, state_axes, kernels, and operators from *spec*.

    Returns:
        Tuple of ``(aliases, state_axes, kernels, operators)``.
    """
    aliases = _ensure_str_dict(spec.get("aliases"), name="aliases")
    state_axes = (
        _normalize_state_axes(
            spec.get("state_axes"), axis_names=axis_names, state_set=state_set
        )
        if state_set is not None
        else {}
    )
    kernels_meta = _normalize_kernels(
        spec.get("kernels") or _get_meta_field(spec, "kernels"),
        axis_names=axis_names,
    )
    operators_raw = spec.get("operators") or _get_meta_field(spec, "operators")
    operators_meta = _normalize_operators(
        operators_raw,
        axis_names=axis_names,
        states=operator_states,
        axes=axes,
    )
    return aliases, state_axes, kernels_meta, operators_meta


def _normalize_factorize_axes(raw: object, *, axis_names: Sequence[str]) -> list[str]:
    """Check that ``factorize_axes`` lists declared axes.

    Returns:
        The axis names.

    Raises:
        InvalidRhsSpecError: If ``raw`` is not a list of declared axis names.
    """
    names = [] if raw is None else _ensure_str_list(raw, name="factorize_axes")
    for name in names:
        if name not in axis_names:
            raise InvalidRhsSpecError(
                detail=f"factorize_axes references unknown axis {name!r}"
            )
    return names


# ---------------------------------------------------------------------------
# Public normalization entry points
# ---------------------------------------------------------------------------


_HISTORY_CALL = re.compile(r"\b(?:history|delay|convolve_history)\s*\(")


def _may_have_history(spec: Mapping[str, Any]) -> bool:
    """Return whether any string in the raw spec could call a history helper.

    A conservative text check: a false positive only costs a full IR scan at
    compile time, and a history operator can't appear without one of these
    helper calls in the source.
    """
    stack: list[object] = [spec]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            if _HISTORY_CALL.search(value):
                return True
        elif isinstance(value, _MappingABC):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
    return False


def normalize_rhs(
    spec: Mapping[str, Any] | ExprSpec | TransitionsSpec | None,
) -> NormalizedRhs:
    """Normalize a RHS specification into a backend-facing representation.

    Keys that op_system does not recognize give an ``UnknownSpecKeyWarning``.

    Args:
        spec: Raw RHS specification mapping, or its typed form.

    Returns:
        Backend-facing normalized RHS representation.
    """
    spec = as_mapping(spec)
    warn_unknown_keys(spec, stacklevel=2)
    return _normalize_rhs(spec)


def _normalize_rhs(spec: Mapping[str, Any] | None) -> NormalizedRhs:
    """Normalize a specification whose unread keys were already reported.

    Returns:
        Backend-facing normalized RHS representation.

    Raises:
        InvalidRhsSpecError: If the specification is missing.
        UnsupportedFeatureError: If the kind or a feature is unsupported.
    """
    if spec is None:
        raise InvalidRhsSpecError(detail="rhs specification is required")

    kind = spec_kind(spec)

    if kind == "expr":
        if "sparse_routing" in spec:
            raise UnsupportedFeatureError(
                feature="static sparse routing",
                detail="requires transition specifications",
            )
        return normalize_expr_rhs(spec)

    if kind == "transitions":
        return normalize_transitions_rhs(spec)

    raise UnsupportedFeatureError(
        feature=f"rhs.kind={kind}",
        detail="Only 'expr' and 'transitions' are supported in v1.",
    )


def normalize_expr_rhs(spec: Mapping[str, Any]) -> ExprRhs:  # ruff: ignore[complex-structure, too-many-branches, too-many-locals, too-many-statements]
    """Normalize an expression-based RHS specification.

    Args:
        spec: Raw RHS specification mapping.

    Returns:
        Backend-facing normalized RHS representation.

    Raises:
        InvalidRhsSpecError: If validation fails.
    """
    spec = apply_default_axes(spec)
    state_raw = _ensure_str_list(spec.get("state"), name="state")
    if len(state_raw) != len(set(state_raw)):
        raise InvalidRhsSpecError(detail="state contains duplicate names")

    equations_map = spec.get("equations")
    if not isinstance(equations_map, dict):
        raise InvalidRhsSpecError(detail="equations must be a mapping of state->expr")

    equations_map = {_normalize_bracket_key(k): v for k, v in equations_map.items()}

    time_axis_name = _resolve_time_axis_name(spec)
    axes_meta = _normalize_axes(spec.get("axes"), time_axis_name=time_axis_name)
    meta_parts = _normalize_common_meta(
        spec,
        axis_names={"subgroup"} | {ax["name"] for ax in axes_meta},
        state_set=set(state_raw),
        operator_states=state_raw,
        axes=axes_meta,
    )

    meta: dict[str, Any] = {
        "axes": axes_meta,
        "state_axes": meta_parts[1],
        "kernels": meta_parts[2],
        "operators": meta_parts[3],
    }
    meta["op_system_may_have_history"] = _may_have_history(spec)
    for reserved_key in ("sources", "couplings", "constraints"):
        if reserved_key in spec:
            meta[reserved_key] = spec.get(reserved_key)

    state_expanded, state_template_map = _expand_state_templates(
        state_raw, axes=axes_meta
    )
    if len(state_expanded) != len(set(state_expanded)):
        raise InvalidRhsSpecError(detail="expanded state contains duplicates")

    _validate_bare_template_references(
        state_raw,
        state_expanded,
        chain(
            (
                (f"aliases[{key!r}]", value)
                for key, value in (meta_parts[0] or {}).items()
            ),
            ((f"equations[{key!r}]", value) for key, value in equations_map.items()),
        ),
    )

    # Pre-scan raw aliases + equations for shaped-parameter references before
    # alias/template expansion mangles bracketed bases into per-coord names.
    axis_lookup_dict: dict[str, list[str]] = build_axis_lookup(axes_meta)
    coordinate_values = CoordinateValues(axes_meta)
    coordinate_values.rewrite_mapping(meta_parts[0], where="aliases")
    coordinate_values.rewrite_mapping(equations_map, where="equations")
    aliases_raw_map = meta_parts[0] or {}
    name_blocklist = (
        {parse_selector(s)[0] for s in state_raw}
        | set(state_expanded)
        | {parse_selector(_normalize_bracket_key(k))[0] for k in aliases_raw_map}
        | set(aliases_raw_map.keys())
    )
    raw_expressions: list[str] = [
        v for v in aliases_raw_map.values() if isinstance(v, str)
    ]
    raw_expressions.extend(v for v in equations_map.values() if isinstance(v, str))
    shaped_params = _scan_shaped_param_refs(
        raw_expressions,
        name_blocklist=name_blocklist,
        axis_lookup=axis_lookup_dict,
    )
    _reject_legacy_time_varying_field(spec)
    shaped_params, time_varying_full = _partition_time_varying_shaped(
        shaped_params,
        time_axis_name=time_axis_name,
        axis_lookup=axis_lookup_dict,
    )
    meta.update(
        _normalize_time_metadata(
            spec,
            time_axis_name=time_axis_name,
            axes_meta=axes_meta,
            time_varying_params=time_varying_full,
        )
    )
    if time_varying_full:
        _strip_time_axis_in_mapping(
            equations_map,
            tv_full_axes=time_varying_full,
            time_axis_name=time_axis_name,
        )
        if isinstance(meta_parts[0], dict):
            _strip_time_axis_in_mapping(
                meta_parts[0],
                tv_full_axes=time_varying_full,
                time_axis_name=time_axis_name,
            )

    aliases_ir_map, aliases_ir_reduce_map, alias_template_map = (
        _build_aliases_ir_from_raw(
            meta_parts[0],
            axes=axes_meta,
            shaped_params=shaped_params,
            axis_lookup=axis_lookup_dict,
            state_axes=template_layouts(state_template_map),
        )
    )
    template_map_all = {**state_template_map, **alias_template_map}

    chain_block = spec.get("chain")
    if chain_block:
        if not isinstance(chain_block, list):
            raise InvalidRhsSpecError(detail="chain must be a list if provided")
        _apply_expr_chains(
            chains=chain_block,
            state_expanded=state_expanded,
            equations_map=equations_map,
        )
        coordinate_values.rewrite_mapping(equations_map, where="equations")
    if coordinate_values.axes:
        shaped_params.update(coordinate_values.axes)
        meta["op_system_synth_constants"] = coordinate_values.values

    unknown_keys = [
        k
        for k in equations_map
        if k not in state_expanded and k not in template_map_all
    ]
    if unknown_keys:
        raise InvalidRhsSpecError(
            detail=f"unknown equation key(s): {sorted(unknown_keys)}"
        )

    equations_ir_built, equations_ir_reduce, all_syms = _build_equations_ir_from_raw(
        state_expanded=state_expanded,
        equations_map=equations_map,
        template_map=template_map_all,
        axes=axes_meta,
        shaped_params=shaped_params,
        axis_lookup=axis_lookup_dict,
        aliases_ir=aliases_ir_map,
    )
    # Collect free symbols from alias bodies (alias bodies may reference
    # params not appearing in any equation directly). Walk the *reduce*
    # map (Reduce nodes still folded) rather than the fully expanded
    # map: alias inlining is identical between the two, but the reduce
    # form is orders of magnitude smaller for continuum specs. Share a
    # single id-keyed memo across the per-cell entries so common
    # subtrees are visited at most once (issue #145).
    fs_memo: dict[int, frozenset[str]] = {}
    for alias_ir_val in aliases_ir_reduce_map.values():
        all_syms |= free_symbols(alias_ir_val, memo=fs_memo)

    _maybe_attach_initial_state(
        meta,
        spec.get("initial_state"),
        axes=axes_meta,
        template_map=template_map_all,
    )

    meta["shaped_params"] = tuple(sorted(shaped_params.items()))
    meta["time_axis"] = time_axis_name
    meta["time_varying_params"] = tuple(sorted(time_varying_full.items()))

    if factorize_axes := _normalize_factorize_axes(
        spec.get("factorize_axes"), axis_names=[ax["name"] for ax in axes_meta]
    ):
        meta["factorize_axes"] = factorize_axes

    state_set = set(state_expanded)
    shaped_set = set(shaped_params)
    time_varying_set = set(time_varying_full)
    axis_name_set = set(axis_lookup_dict)
    template_base_set = {parse_selector(k)[0] for k in template_map_all}
    # Share an identity-keyed unparse memo between the equation and
    # alias rendering passes so subexpressions that recur across alias
    # bodies and equations (e.g. coord-pinned copies of the same
    # alias template body) are rendered only once (issue #145).
    unparse_memo: dict[tuple[int, int, bool], str] = {}
    equations_strings = _derive_equation_strings_lazy(
        equations_ir_built, _unparse_memo=unparse_memo
    )
    aliases_strings = _derive_alias_strings(
        aliases_ir_map, aliases_ir_map, _unparse_memo=unparse_memo
    )

    param_names = _sorted_unique(
        sym
        for sym in all_syms
        if sym not in state_set
        and sym not in aliases_ir_map
        and sym not in shaped_set
        and sym not in time_varying_set
        and sym not in axis_name_set
        and sym not in template_base_set
        and sym not in _SHAPED_PARAM_BUILTIN_NAMES
    )

    state_templates = _build_state_templates(
        state_raw,
        axes=axes_meta,
        state_template_map=state_template_map,
        state_expanded=state_expanded,
    )
    meta.update(
        _state_declaration_metadata(
            spec.get("state_metadata"),
            templates=state_templates,
            axes=axes_meta,
            state_axes=meta_parts[1],
        )
    )
    normalized = ExprRhs(
        state_names=tuple(state_expanded),
        equations=equations_strings,
        aliases=aliases_strings,
        param_names=param_names,
        all_symbols=frozenset(all_syms | set(aliases_ir_map.keys())),
        meta=meta,
        state_templates=state_templates,
        shaped_params=tuple(sorted(shaped_params.items())),
        time_varying_params=tuple(sorted(time_varying_full.items())),
        aliases_ir=aliases_ir_map,
        equations_ir=equations_ir_built,
        aliases_ir_reduce=aliases_ir_reduce_map,
        equations_ir_reduce=equations_ir_reduce,
        alias_templates=_build_alias_templates(
            aliases_raw_map,
            axes=axes_meta,
            alias_template_map=alias_template_map,
        ),
    )
    return _finish_observables(normalized, spec)


# ---------------------------------------------------------------------------
# transitions kind helpers
# ---------------------------------------------------------------------------


def _discover_pinned_token_masks(  # ruff: ignore[complex-structure]
    transitions_raw: list[Mapping[str, Any]],
    *,
    axis_lookup: dict[str, list[str]],
) -> tuple[dict[tuple[str, str], str], dict[str, tuple[float, ...]]]:
    """Discover pinned-token masks and one-hot value tuples.

    Scans transition ``from``/``to`` selectors for ``PinnedToken`` entries
    and allocates a unique mask shaped-param name plus a one-hot value
    tuple for each ``(axis, coord)`` pair encountered.

    Returns:
        ``(mask_names, mask_values)`` where ``mask_names`` maps
        ``(axis, coord) -> mask_name`` and ``mask_values`` maps
        ``mask_name -> tuple[float, ...]`` (1.0 at the pinned coord index,
        0.0 elsewhere; length equals the axis cardinality).
    """
    mask_names: dict[tuple[str, str], str] = {}
    mask_values: dict[str, tuple[float, ...]] = {}
    for tr in transitions_raw:
        if not isinstance(tr, _MappingABC):
            continue
        for key in ("from", "to"):
            s = tr.get(key)
            if not isinstance(s, str):
                continue
            try:
                _, tokens = parse_selector(s)
            except (InvalidRhsSpecError, ValueError):
                continue
            for tok in tokens:
                if not isinstance(tok, PinnedToken):
                    continue
                if tok.axis not in axis_lookup:
                    continue
                coords = axis_lookup[tok.axis]
                if tok.coord not in coords:
                    continue
                key2 = (tok.axis, tok.coord)
                if key2 in mask_names:
                    continue
                idx = coords.index(tok.coord)
                name = f"__op_system_mask__{tok.axis}__{idx}"
                mask_names[key2] = name
                mask_values[name] = tuple(
                    1.0 if i == idx else 0.0 for i in range(len(coords))
                )
    return mask_names, mask_values


@contextlib.contextmanager
def _raise_recursion_limit(needed: int, old_limit: int) -> Iterator[None]:
    """Temporarily raise ``sys.setrecursionlimit`` to ``needed``.

    Restores ``old_limit`` on exit. Extracted as a context manager so
    callers can use ``with`` instead of an extra ``try`` nesting level
    around their hot loops.
    """
    if needed > old_limit:
        sys.setrecursionlimit(needed)
    try:
        yield
    finally:
        if needed > old_limit:
            sys.setrecursionlimit(old_limit)


def _enumerate_template_cell_names(
    base: str,
    template_tokens: tuple[Any, ...],
    *,
    cells_by_base: Mapping[str, list[str]],
    enum_cache: dict[tuple[str, tuple[Any, ...]], list[str]],
) -> list[str]:
    """Return all concrete cell names matching a template.

    ``cells_by_base`` (built once per call to
    ``_build_transition_equations_ir``) already holds every concrete cell
    name grouped by base in the canonical state-template ordering, so the
    set of cells matching a wildcard-only template is just the bucket for
    that base. Falls back to ``[base]`` when the template has no axis
    tokens at all (the lookup would then equal ``[base]`` anyway, but the
    empty/no-axes case is rare and not on the hot path).
    """
    if template_tokens:
        cached = cells_by_base.get(base)
        if cached is not None:
            return cached
        return [base]
    cache_key = (base, template_tokens)
    cached_full = enum_cache.get(cache_key)
    if cached_full is not None:
        return cached_full
    enum_cache[cache_key] = [base]
    return [base]


def _memoize_unparse(
    rate_key: tuple[str, ...],
    memo: dict[tuple[str, ...], Deferred[str]],
    ir_rate_full: Deferred[Expr],
) -> Deferred[str]:
    """Return the text of ``ir_rate_full``, with one value for each ``rate_key``."""
    cached = memo.get(rate_key)
    if cached is None:
        cached = Deferred(_unparse_rate, ir_rate_full)
        memo[rate_key] = cached
    return cached


def _unparse_rate(rate: Deferred[Expr]) -> str:
    old_limit = sys.getrecursionlimit()
    with _raise_recursion_limit(max(old_limit, 10_000), old_limit):
        return unparse_ir(rate())


def _flow_of(rate: Deferred[Expr], source: Expr) -> Expr:
    return Apply(op="*", args=(rate(), source))


def _negative_of(flow: Deferred[Expr]) -> Expr:
    return Apply(op="neg", args=(flow(),))


def _read_deferred(_index: int, cell: Deferred[Expr]) -> Expr:
    return cell()


def _sum_of_terms(terms: tuple[Expr | Deferred[Expr], ...]) -> Expr:
    """Build the full equation of one cell.

    Returns:
        The sum of the terms, or zero.
    """
    if not terms:
        return Literal(value=0.0)
    old_limit = sys.getrecursionlimit()
    with _raise_recursion_limit(max(old_limit, 10_000), old_limit):
        built = tuple(term() if isinstance(term, Deferred) else term for term in terms)
    return built[0] if len(built) == 1 else Apply(op="+", args=built)


def _rate_references_alias(ir_rate_raw: Expr, alias_base_set: Collection[str]) -> bool:
    """Return True if any ``Sym``/``Subscript`` in ``ir_rate_raw`` names an alias."""
    return any(
        isinstance(node, (Sym, Subscript)) and node.name in alias_base_set
        for node in walk(ir_rate_raw)
    )


def _rate_ir_for_combo(  # ruff: ignore[too-many-arguments]
    *,
    rate_key: tuple[str, ...],
    combo: tuple[str, ...],
    wildcard_axes: Sequence[str],
    assignment: dict[str, str] | None,
    ir_rate_raw: Expr,
    axes: list[dict[str, Any]],
    shaped: Mapping[str, tuple[str, ...]],
    ax_lookup_dict: Mapping[str, list[str]],
    ax_positions: Mapping[str, Mapping[str, int]],
    rate_ir_reduce_memo: dict[tuple[str, ...], Expr],
    rate_ir_full_memo: dict[tuple[str, ...], Deferred[Expr]],
) -> tuple[Expr, Deferred[Expr], dict[str, str] | None]:
    """Look up or build the per-combo rate IR (Reduce and full forms).

    The full form has one term for each summed coordinate, so it is built when it is
    read.

    Returns:
        ``(ir_rate_reduce, ir_rate_full, assignment)`` where ``assignment``
        is materialized lazily on memo miss and threaded back to the caller
        so it can be reused for subsequent renderings.
    """
    from op_system._ir_expand import expand_reduce_pointwise  # ruff: ignore[import-outside-top-level]

    cached_rate_reduce = rate_ir_reduce_memo.get(rate_key)
    if cached_rate_reduce is None:
        assignment = assignment or dict(zip(wildcard_axes, combo, strict=True))
        cached_rate_reduce = expand_inline_templates(
            ir_rate_raw,
            assignment=assignment,
            shaped_params=shaped,
            axis_positions=ax_positions,
        )
        rate_ir_reduce_memo[rate_key] = cached_rate_reduce
    cached_rate_full = rate_ir_full_memo.get(rate_key)
    if cached_rate_full is None:
        assignment = assignment or dict(zip(wildcard_axes, combo, strict=True))
        cached_rate_full = Deferred(
            partial(
                expand_reduce_pointwise,
                axes=axes,
                shaped_params=shaped,
                lhs_assignment=assignment,
                axis_coords=ax_lookup_dict,
            ),
            cached_rate_reduce,
        )
        rate_ir_full_memo[rate_key] = cached_rate_full
    return cached_rate_reduce, cached_rate_full, assignment


def _synthesize_template_uniform(  # ruff: ignore[too-many-arguments]
    *,
    frm_base: str | None,
    frm_tokens: list[Any],
    to_base: str,
    to_tokens: list[Any],
    pinned_tokens_from: list[PinnedToken],
    pinned_tokens_to: list[PinnedToken],
    ir_rate_raw: Expr,
    masks: Mapping[tuple[str, str], str],
    reduce_bindings_axes: list[str],
    axes: list[dict[str, Any]],
    shaped: Mapping[str, tuple[str, ...]],
    ax_lookup_dict: dict[str, list[str]],
    cells_by_base: Mapping[str, list[str]],
    enum_cache: dict[tuple[str, tuple[Any, ...]], list[str]],
    d_ir_reduce: dict[str, list[Expr]],
    d_ir_full: dict[str, list[Expr | Deferred[Expr]]],
    all_syms: set[str],
) -> None:
    """Synthesize the template-uniform IR for one transition.

    The source side installs a ``-flow`` body in every cell of the
    from-template; the destination side installs a
    ``Reduce(sum_over, ...)`` (or just the body when there are no
    from-template-only axes) in every cell of the to-template. Each
    pinned ``(axis, coord)`` selector multiplies the body by a one-hot
    mask shaped param so that only the pinned slab contributes; the
    mask zeroes out the non-pinned slabs before the surrounding Reduce
    sums them away. A source-only transition installs just its rate,
    multiplied by destination masks, and has no depletion contribution.

    Mutates ``d_ir_reduce``, ``d_ir_full``, and ``all_syms`` in place.
    """
    from op_system._ir_expand import expand_reduce_pointwise  # ruff: ignore[import-outside-top-level]

    to_names_for_synthesis = set(
        _enumerate_template_cell_names(
            to_base,
            tuple(to_tokens),
            cells_by_base=cells_by_base,
            enum_cache=enum_cache,
        )
    )
    from_names_for_synthesis = (
        set(
            _enumerate_template_cell_names(
                frm_base,
                tuple(frm_tokens),
                cells_by_base=cells_by_base,
                enum_cache=enum_cache,
            )
        )
        if frm_base is not None
        else set()
    )

    def _mask_sub(tok: PinnedToken) -> Subscript:
        return Subscript(
            name=masks[tok.axis, tok.coord],
            indices=(AxisIndex(axis=tok.axis, coord=None),),
        )

    # To-side body: rate * from-state * from-pinned masks, all summed
    # over reduce bindings; then multiplied by to-side pinned masks
    # (which use to-cell coords). Rate lives inside the reduce so
    # per-axis terms such as ``theta[imm]`` correctly bind to the
    # reduce loop.
    inner_to = ir_rate_raw
    if frm_base is not None:
        from_subscript = Subscript(
            name=frm_base,
            indices=tuple(
                AxisIndex(axis=tok.axis, coord=None)
                for tok in frm_tokens
                if isinstance(tok, (WildcardToken, PinnedToken))
            ),
        )
        inner_to = Apply(op="*", args=(ir_rate_raw, from_subscript))
    for tok in pinned_tokens_from:
        inner_to = Apply(op="*", args=(inner_to, _mask_sub(tok)))
    synth_to: Expr
    if reduce_bindings_axes:
        flow_bindings, flow_body = bind_flow_axes(
            inner_to, reduce_bindings_axes, axis_coords=ax_lookup_dict
        )
        synth_to = Reduce(kind="sum_over", bindings=flow_bindings, body=flow_body)
    else:
        synth_to = inner_to
    for tok in pinned_tokens_to:
        synth_to = Apply(op="*", args=(synth_to, _mask_sub(tok)))

    # From-side body: rate * from-state * masks for FROM-side pinned
    # tokens only (to-side pinned axes may not be in the from-template
    # and would broadcast incorrectly).
    synth_neg = Apply(op="neg", args=(inner_to,))

    all_syms |= free_symbols(synth_to)
    # Pointwise-expand the synthesized IR ONCE at the template level so
    # ``d_ir_full`` (the per-cell equation IR consumed by downstream
    # code via ``ir_to_ast_expr``) stays Reduce-free. With
    # ``lhs_assignment={}``, only the explicit reduce bindings are
    # enumerated; wildcard template axes remain symbolic
    # (``AxisIndex(coord=None)``) so the resulting IR is identical
    # across every cell of the template and can be shared by object
    # identity (issue #145). Without this, every cell of a synthesized
    # transition would need its own per-cell pointwise expansion and
    # the per-cell ``inline_aliases`` would not hit the shared
    # ``result_memo``.
    synth_to_full = Deferred(
        partial(
            expand_reduce_pointwise,
            axes=axes,
            shaped_params=shaped,
            open_axes=ax_lookup_dict,
            axis_coords=ax_lookup_dict,
        ),
        synth_to,
    )
    synth_neg_full = Deferred(
        partial(
            expand_reduce_pointwise,
            axes=axes,
            shaped_params=shaped,
            open_axes=ax_lookup_dict,
            axis_coords=ax_lookup_dict,
        ),
        synth_neg,
    )
    for to_name in to_names_for_synthesis:
        d_ir_reduce[to_name].append(synth_to)
        d_ir_full[to_name].append(synth_to_full)
    for from_name in from_names_for_synthesis:
        d_ir_reduce[from_name].append(synth_neg)
        d_ir_full[from_name].append(synth_neg_full)


@dataclass(frozen=True, slots=True)
class _RoutingParts:
    """Validated structure of one routing transition."""

    axis: str
    source_alias: str | None
    target_alias: str
    from_tokens: tuple[Any, ...]
    to_tokens: tuple[Any, ...]


def _routing_alias(token: Any) -> tuple[str, str] | None:  # ruff: ignore[any-type]
    """Return ``(axis, alias)`` for an ``axis:alias`` selector token."""
    if isinstance(token, WildcardToken) and ":" in token.axis:
        axis, alias = (part.strip() for part in token.axis.split(":", 1))
        return axis, alias
    return None


def _check_wildcard_axes(
    tokens: Iterable[object], axis_lookup: Mapping[str, list[str]], *, where: str
) -> None:
    """Reject a selector that names an axis which is not declared.

    ``_routing_parts`` checks routed ``axis:alias`` tokens. An unknown pinned
    coordinate is found when the selected state is looked up.

    Raises:
        InvalidRhsSpecError: If a wildcard axis is not declared.
    """
    for token in tokens:
        if not isinstance(token, WildcardToken) or _routing_alias(token) is not None:
            continue
        if token.axis not in axis_lookup:
            raise InvalidRhsSpecError(
                detail=f"{where} references unknown axis {token.axis!r}"
            )


def _check_reactants(
    reactants: object,
    *,
    where: str,
    state_axes: Mapping[str, tuple[str, ...]],
    axis_lookup: Mapping[str, list[str]],
) -> None:
    """Check each explicit reactant's selector, whether or not it is used.

    Only a named transition becomes a reaction, which checks its reactants
    further.
    """
    if isinstance(reactants, list):
        for entry in reactants:
            check_reactant_selector(
                entry["state"],
                where=where,
                state_axes=state_axes,
                axis_lookup=axis_lookup,
            )


def _check_routed_state(
    base: str,
    tokens: Sequence[PinnedToken | WildcardToken],
    *,
    state_axes: Mapping[str, tuple[str, ...]],
    axis_lookup: Mapping[str, list[str]],
    where: str,
) -> None:
    """Reject a routing selector that does not select a declared state's axes.

    Raises:
        InvalidRhsSpecError: If the state, its set of axes or a coordinate does not
            match.
    """
    if base not in state_axes:
        raise InvalidRhsSpecError(detail=f"{where} not in state")
    # Spaces around the colon of ``axis : alias`` are allowed.
    axes = {token.axis.partition(":")[0].strip() for token in tokens}
    if axes != set(state_axes[base]):
        raise InvalidRhsSpecError(
            detail=f"{where} must select axes {state_axes[base]!r} of state {base!r}"
        )
    for token in tokens:
        if (
            isinstance(token, PinnedToken)
            and token.coord not in axis_lookup[token.axis]
        ):
            raise InvalidRhsSpecError(
                detail=f"{where} pins unknown coordinate {token.axis}={token.coord}"
            )


def _routing_parts(  # ruff: ignore[complex-structure, too-many-branches, too-many-arguments]
    *,
    frm_tokens: list[Any],
    to_tokens: list[Any],
    source_only: bool,
    ir_rate_raw: Expr,
    axis_lookup: Mapping[str, list[str]],
    where: str,
) -> _RoutingParts | None:
    """Validate a routing transition; return ``None`` for ordinary transitions.

    A matrix-routing transition binds one axis under two aliases, ``from``
    with ``axis:i`` and ``to`` with ``axis:j``, and its rate references both
    (for example ``K[imm:i, imm:j]``). A target-only fanout instead omits the
    routed axis from ``from``, binds it only as ``axis:j`` on ``to``, and
    references that target alias in the rate. v1 allows one routed axis per
    transition, and ``from``/``to`` must otherwise use the same axes.

    Returns:
        The routed axis, aliases, and selector tokens, or ``None`` when
        neither selector uses ``axis:alias``.

    Raises:
        InvalidRhsSpecError: If an ``axis:alias`` token is used invalidly.
    """
    from_aliases = [a for a in (_routing_alias(t) for t in frm_tokens) if a]
    to_aliases = [a for a in (_routing_alias(t) for t in to_tokens) if a]
    if not from_aliases and not to_aliases:
        return None
    if source_only:
        raise InvalidRhsSpecError(
            detail=f"{where}: routing with axis:alias requires a 'from' selector"
        )
    if len(from_aliases) > 1 or len(to_aliases) != 1:
        raise InvalidRhsSpecError(
            detail=(
                f"{where}: a routing transition binds exactly one axis:alias in "
                "'to' and at most one in 'from' (one routed axis per transition)"
            )
        )
    to_axis, target_alias = to_aliases[0]
    source_alias: str | None = None
    axis = to_axis
    if from_aliases:
        from_axis, source_alias = from_aliases[0]
    else:
        from_axis = to_axis
    if from_axis != to_axis:
        raise InvalidRhsSpecError(
            detail=(
                f"{where}: 'from' routes axis {from_axis!r} but 'to' routes {to_axis!r}"
            )
        )
    if axis not in axis_lookup:
        raise InvalidRhsSpecError(detail=f"{where}: unknown routed axis {axis!r}")
    aliases = tuple(
        alias for alias in (source_alias, target_alias) if alias is not None
    )
    for alias in aliases:
        if not alias.isidentifier() or alias in axis_lookup:
            raise InvalidRhsSpecError(
                detail=(
                    f"{where}: alias {alias!r} must be an identifier, not an axis name"
                )
            )
    if source_alias is not None and source_alias == target_alias:
        raise InvalidRhsSpecError(
            detail=f"{where}: source and target aliases must differ"
        )

    def _plain_axes(tokens: list[Any]) -> list[str]:
        return [t.axis for t in tokens if _routing_alias(t) is None]

    from_axes, to_axes = _plain_axes(frm_tokens), _plain_axes(to_tokens)
    if axis in from_axes or axis in to_axes:
        raise InvalidRhsSpecError(
            detail=f"{where}: routed axis {axis!r} also appears without an alias"
        )
    if sorted(from_axes) != sorted(to_axes):
        raise InvalidRhsSpecError(
            detail=(
                f"{where}: routing 'from' and 'to' must use the same axes apart "
                f"from {axis!r}; got {sorted(from_axes)} and {sorted(to_axes)}"
            )
        )
    pinned = [
        {
            token.axis
            for token in tokens
            if isinstance(token, PinnedToken)
            and len(axis_lookup.get(token.axis, ())) > 1
        }
        for tokens in (frm_tokens, to_tokens)
    ]
    if one_sided := sorted(pinned[0] ^ pinned[1]):
        # Such a transition would add or remove the flow once per coordinate.
        raise InvalidRhsSpecError(
            detail=(
                f"{where}: routing must pin {', '.join(map(repr, one_sided))} on both "
                "'from' and 'to' or on neither"
            )
        )
    referenced: set[str] = set()
    unexpected: set[str] = set()
    for node in walk(ir_rate_raw):
        if isinstance(node, Subscript):
            for index in node.indices:
                if index.coord in aliases:
                    if index.axis != axis:
                        raise InvalidRhsSpecError(
                            detail=(
                                f"{where}: alias {index.coord!r} belongs to axis "
                                f"{axis!r} but is used on {index.axis!r}"
                            )
                        )
                    referenced.add(index.coord)
                elif index.axis == axis and index.coord is not None:
                    unexpected.add(index.coord)
    if unexpected:
        raise InvalidRhsSpecError(
            detail=(
                f"{where}: routing rate uses unexpected aliases on {axis!r}: "
                f"{sorted(unexpected)}"
            )
        )
    missing = [alias for alias in aliases if alias not in referenced]
    if missing:
        expected = (
            f"{axis}:{source_alias} and {axis}:{target_alias}"
            if source_alias is not None
            else f"{axis}:{target_alias}"
        )
        raise InvalidRhsSpecError(
            detail=(
                f"{where}: routing rate must reference {expected}; missing {missing}"
            )
        )
    return _RoutingParts(
        axis=axis,
        source_alias=source_alias,
        target_alias=target_alias,
        from_tokens=tuple(frm_tokens),
        to_tokens=tuple(to_tokens),
    )


def _replace_alias(expr: Expr, axis: str, alias: str) -> Expr:
    """Replace ``axis:alias`` subscripts with the bare (cell) ``axis`` index.

    Returns:
        ``expr`` with every ``axis:alias`` subscript index made bare.
    """
    if isinstance(expr, Subscript):
        return Subscript(
            name=expr.name,
            indices=tuple(
                AxisIndex(axis=axis, coord=None, kind=index.kind)
                if index.axis == axis and index.coord == alias
                else index
                for index in expr.indices
            ),
        )
    if isinstance(expr, Apply):
        return Apply(
            op=expr.op, args=tuple(_replace_alias(a, axis, alias) for a in expr.args)
        )
    if isinstance(expr, Reduce):
        return Reduce(
            kind=expr.kind,
            bindings=expr.bindings,
            body=_replace_alias(expr.body, axis, alias),
            filters=expr.filters,
            kernel=expr.kernel,
        )
    return expr


def _synthesize_routing(  # ruff: ignore[too-many-arguments, complex-structure]
    *,
    parts: _RoutingParts,
    frm_base: str,
    to_base: str,
    ir_rate_raw: Expr,
    masks: Mapping[tuple[str, str], str],
    axes: list[dict[str, Any]],
    shaped: Mapping[str, tuple[str, ...]],
    ax_lookup_dict: dict[str, list[str]],
    cells_by_base: Mapping[str, list[str]],
    enum_cache: dict[tuple[str, tuple[Any, ...]], list[str]],
    d_ir_reduce: dict[str, list[Expr]],
    d_ir_full: dict[str, list[Expr | Deferred[Expr]]],
    all_syms: set[str],
    outflow_rate: Expr | None = None,
) -> None:
    """Install template-level inflow and outflow reductions for a routing transition.

    With routed axis ``a``, aliases ``i`` (source) and ``j`` (target), and
    per-capita rate ``R[i, j]``, every target cell gains
    ``sum_i R[i, a] X_S[i]`` and every source cell loses
    ``X_S[a] sum_j R[a, j]``. For target-only fanout, the source lacks axis
    ``a`` and ``source_alias`` is ``None``: the corresponding terms are
    ``R[a] X_S`` and ``-X_S sum_j R[j]``. Pinned source axes are bound inside
    the inflow reduction and selected with one-hot masks; pinned target axes
    multiply the inflow. When matrix-routing source and target cells coincide,
    diagonal inflow and outflow cancel exactly. Both terms are expanded once
    at the template level and shared by identity across cells, like
    ``_synthesize_template_uniform``.

    ``outflow_rate`` replaces the per-source total ``sum_j R[a, j]`` with an
    expression in the bare routed axis. Axis-wide coordinate shifts use it to
    avoid summing a one-hot row and to remove boundary mass that has no
    target cell.
    """
    from op_system._ir_expand import expand_reduce_pointwise  # ruff: ignore[import-outside-top-level]

    axis = parts.axis
    pinned_from = [t for t in parts.from_tokens if isinstance(t, PinnedToken)]
    pinned_to = [t for t in parts.to_tokens if isinstance(t, PinnedToken)]

    def _mask(token: PinnedToken) -> Subscript:
        return Subscript(
            name=masks[token.axis, token.coord],
            indices=(AxisIndex(axis=token.axis, coord=None),),
        )

    def _indices(alias: str | None) -> tuple[AxisIndex, ...]:
        out: list[AxisIndex] = []
        for token in parts.from_tokens:
            routed = _routing_alias(token)
            if routed is not None:
                out.append(AxisIndex(axis=axis, coord=alias))
            else:
                out.append(AxisIndex(axis=token.axis, coord=None))
        return tuple(out)

    rate_in = _replace_alias(ir_rate_raw, axis, parts.target_alias)

    inflow_body: Expr = Apply(
        op="*",
        args=(rate_in, Subscript(name=frm_base, indices=_indices(parts.source_alias))),
    )
    for token in pinned_from:
        inflow_body = Apply(op="*", args=(inflow_body, _mask(token)))
    pinned_bindings, inflow_body = bind_flow_axes(
        inflow_body, [t.axis for t in pinned_from], axis_coords=ax_lookup_dict
    )
    if parts.source_alias is None:
        inflow: Expr = (
            Reduce(
                kind="apply_along",
                bindings=pinned_bindings,
                body=inflow_body,
                kernel="sum",
            )
            if pinned_from
            else inflow_body
        )
        total_rate_body = ir_rate_raw
    else:
        inflow = Reduce(
            kind="apply_along",
            bindings=((axis, parts.source_alias), *pinned_bindings),
            body=inflow_body,
            kernel="sum",
        )
        total_rate_body = _replace_alias(ir_rate_raw, axis, parts.source_alias)
    for token in pinned_to:
        inflow = Apply(op="*", args=(inflow, _mask(token)))

    source_state: Expr = Subscript(name=frm_base, indices=_indices(None))
    for token in pinned_from:
        source_state = Apply(op="*", args=(source_state, _mask(token)))
    total_rate: Expr = (
        Reduce(
            kind="apply_along",
            bindings=((axis, parts.target_alias),),
            body=total_rate_body,
            kernel="sum",
        )
        if outflow_rate is None
        else outflow_rate
    )
    outflow: Expr = Apply(
        op="neg", args=(Apply(op="*", args=(source_state, total_rate)),)
    )

    all_syms |= free_symbols(inflow) | free_symbols(outflow)
    inflow_full = Deferred(
        partial(
            expand_reduce_pointwise,
            axes=axes,
            shaped_params=shaped,
            open_axes=ax_lookup_dict,
            axis_coords=ax_lookup_dict,
        ),
        inflow,
    )
    outflow_full = Deferred(
        partial(
            expand_reduce_pointwise,
            axes=axes,
            shaped_params=shaped,
            open_axes=ax_lookup_dict,
            axis_coords=ax_lookup_dict,
        ),
        outflow,
    )

    def _cells(base: str, tokens: tuple[Any, ...]) -> list[str]:
        plain = tuple(
            WildcardToken(axis=axis) if _routing_alias(t) is not None else t
            for t in tokens
        )
        return _enumerate_template_cell_names(
            base, plain, cells_by_base=cells_by_base, enum_cache=enum_cache
        )

    for cell in _cells(to_base, parts.to_tokens):
        d_ir_reduce[cell].append(inflow)
        d_ir_full[cell].append(inflow_full)
    for cell in _cells(frm_base, parts.from_tokens):
        d_ir_reduce[cell].append(outflow)
        d_ir_full[cell].append(outflow_full)


_SHIFT_SOURCE_ALIAS = "op_shift_src"
_SHIFT_TARGET_ALIAS = "op_shift_dst"


def _synthesize_coord_shift(  # ruff: ignore[too-many-arguments]
    *,
    shift: _AxisShift,
    base: str,
    tokens: list[Any],
    ir_rate: Expr,
    masks: Mapping[tuple[str, str], str],
    axes: list[dict[str, Any]],
    shaped: Mapping[str, tuple[str, ...]],
    ax_lookup_dict: dict[str, list[str]],
    cells_by_base: Mapping[str, list[str]],
    enum_cache: dict[tuple[str, tuple[Any, ...]], list[str]],
    d_ir_reduce: dict[str, list[Expr]],
    d_ir_full: dict[str, list[Expr | Deferred[Expr]]],
    all_syms: set[str],
) -> None:
    """Lower an axis-wide coordinate shift as one routing transition per template.

    The shift is matrix routing along ``shift.axis`` with the synthesized
    one-hot matrix ``M[i, j] = [j == i + step]`` and per-capita rate
    ``r[i] * M[i, j]``, where ``r`` is the transition rate evaluated at the
    source coordinate. Target cell ``k`` therefore gains
    ``r[k - step] X[k - step]``. Each source cell loses ``r[k] X[k]`` under
    ``absorb``, and ``r[k] X[k] keep[k]`` under ``stay``, where ``keep`` is
    zero for sources whose target leaves the axis. Both terms are built once
    per template, so compile cost does not grow with the number of
    coordinate pairs, and the cell values match the equivalent pairwise
    ``coord_shift`` entries.
    """
    axis = shift.axis
    matrix_name, keep_name = coord_shift_constant_names(axis, shift.tag())

    def _aliased(alias: str) -> tuple[Any, ...]:
        return tuple(
            WildcardToken(axis=f"{axis}:{alias}") if tok.axis == axis else tok
            for tok in tokens
        )

    source_rate = _apply_axis_substitution(
        ir_rate, {axis: AxisIndex(axis=axis, coord=_SHIFT_SOURCE_ALIAS)}
    )
    routed_rate = Apply(
        op="*",
        args=(
            source_rate,
            Subscript(
                name=matrix_name,
                indices=(
                    AxisIndex(axis=axis, coord=_SHIFT_SOURCE_ALIAS),
                    AxisIndex(axis=axis, coord=_SHIFT_TARGET_ALIAS),
                ),
            ),
        ),
    )
    outflow_rate: Expr = ir_rate
    if shift.boundary == "stay":
        outflow_rate = Apply(
            op="*",
            args=(
                ir_rate,
                Subscript(name=keep_name, indices=(AxisIndex(axis=axis),)),
            ),
        )
    _synthesize_routing(
        parts=_RoutingParts(
            axis=axis,
            source_alias=_SHIFT_SOURCE_ALIAS,
            target_alias=_SHIFT_TARGET_ALIAS,
            from_tokens=_aliased(_SHIFT_SOURCE_ALIAS),
            to_tokens=_aliased(_SHIFT_TARGET_ALIAS),
        ),
        frm_base=base,
        to_base=base,
        ir_rate_raw=routed_rate,
        masks=masks,
        axes=axes,
        shaped=shaped,
        ax_lookup_dict=ax_lookup_dict,
        cells_by_base=cells_by_base,
        enum_cache=enum_cache,
        d_ir_reduce=d_ir_reduce,
        d_ir_full=d_ir_full,
        all_syms=all_syms,
        outflow_rate=outflow_rate,
    )


def _build_transition_equations_ir(  # ruff: ignore[complex-structure, too-many-branches, too-many-arguments, too-many-locals, too-many-statements]
    transitions_raw: list[Mapping[str, Any]],
    *,
    state_set: set[str],
    state_expanded: list[str],
    axes: list[dict[str, Any]],
    axis_lookup: dict[str, list[str]],
    template_map: Mapping[str, list[tuple[str, dict[str, str]]]],
    state_axes: Mapping[str, tuple[str, ...]],
    shaped_params: Mapping[str, tuple[str, ...]] | None = None,
    mask_names: Mapping[tuple[str, str], str] | None = None,
    time_axis_name: str | None = None,
    alias_bases: set[str] | None = None,
) -> tuple[
    _LazyCells,
    tuple[Expr | None, ...],
    list[dict[str, Any]],
    set[str],
]:
    """Build per-state equation IR and expanded transitions from raw transition specs.

    Returns:
        ``(equations_ir_pre, equations_ir_reduce_pre, transitions_expanded, all_syms)``

    Raises:
        InvalidRhsSpecError: If any transition is invalid.
    """
    from op_system._ir_expand import (  # ruff: ignore[import-outside-top-level]
        check_reductions,
        expand_reduce_pointwise,
    )

    shaped = dict(shaped_params or {})
    masks = mask_names or {}
    ax_lookup_dict = dict(axis_lookup)
    ax_positions = _build_axis_positions(ax_lookup_dict)
    alias_base_set: set[str] = set(alias_bases or ())
    layouts = template_layouts(template_map)
    d_ir_full: dict[str, list[Expr | Deferred[Expr]]] = {s: [] for s in state_expanded}
    d_ir_reduce: dict[str, list[Expr]] = {s: [] for s in state_expanded}
    all_syms: set[str] = set()
    transitions_expanded_out: list[dict[str, Any]] = []
    # Group ``state_expanded`` by base name once so the per-transition
    # synthesis step can look up "all cells of this template" via a
    # dict access instead of re-rendering every coord combo through
    # ``render_selector`` (which dominated 3+ s on the COVID19_USA
    # continuum spec). Every cell name is ``{base}__{axis_suffix}``
    # (or just ``{base}`` for axis-less templates) and the transition
    # ``state_set`` check below guarantees tokens are in the canonical
    # state-template order, so the grouped lookup matches the result
    # of enumerating the template's wildcard combos. Issue #145.
    cells_by_base: dict[str, list[str]] = {}
    for cell_name in state_expanded:
        cell_base = cell_name.split("__", 1)[0]
        cells_by_base.setdefault(cell_base, []).append(cell_name)
    # Cache: ``(base, template_tokens) -> list[str]`` for
    # ``_enumerate_template_cell_names``. The same (base, tokens) pair is
    # queried once per (from, to) side per combo expansion, so caching cuts
    # the dominant ``render_selector`` walk on continuum specs (issue #145).
    enumerate_template_cell_names_cache: dict[
        tuple[str, tuple[Any, ...]], list[str]
    ] = {}

    substitution_plan: _PreparedSubstitutions | None = None
    old_limit = sys.getrecursionlimit()
    needed = max(old_limit, 10_000)
    with _raise_recursion_limit(needed, old_limit):  # ruff: ignore[too-many-nested-blocks]
        for tr_idx, tr_map in enumerate(transitions_raw):
            # Expansion moves entries, so report the place in the specification.
            where = str(tr_map.get(ORIGIN_KEY, f"transitions[{tr_idx}]"))
            transition = _read_transition(tr_map, where=where)
            tr_valid = dict(tr_map)
            to_s, rate_s = transition.to, transition.rate
            name_s = (
                tr_valid.get("name") if isinstance(tr_valid.get("name"), str) else None
            )

            # ``from: null`` (or omitted ``from``) is treated as a source-only
            # transition: add ``+rate`` to ``to`` with no donor depletion.
            frm_s = transition.source
            source_only = frm_s is None
            if frm_s is None:
                frm_base = ""
                frm_tokens: list[Any] = []
            else:
                frm_base, frm_tokens = parse_selector(frm_s)
            to_base, to_tokens = parse_selector(to_s)
            _check_wildcard_axes(frm_tokens, ax_lookup_dict, where=f"{where}.from")
            _check_wildcard_axes(to_tokens, ax_lookup_dict, where=f"{where}.to")
            _check_reactants(
                tr_valid.get("reactants"),
                where=where,
                state_axes=state_axes,
                axis_lookup=ax_lookup_dict,
            )

            ir_rate_raw = bind_reduced_axes(
                parse_expr_to_ir(rate_s, lower_helpers=True),
                result_axes=transition_axes(frm_tokens, to_tokens, name_s),
                cell_axes=ax_lookup_dict,
                layouts=layouts,
                axis_coords=ax_lookup_dict,
            )
            # The sums are expanded when they are read. An invalid one is refused here.
            check_reductions(ir_rate_raw, axes=axes)
            shift = tr_valid.get(COORD_SHIFT_KEY)
            if isinstance(shift, _AxisShift):
                _synthesize_coord_shift(
                    shift=shift,
                    base=frm_base,
                    tokens=frm_tokens,
                    ir_rate=ir_rate_raw,
                    masks=masks,
                    axes=axes,
                    shaped=shaped,
                    ax_lookup_dict=ax_lookup_dict,
                    cells_by_base=cells_by_base,
                    enum_cache=enumerate_template_cell_names_cache,
                    d_ir_reduce=d_ir_reduce,
                    d_ir_full=d_ir_full,
                    all_syms=all_syms,
                )
                record: dict[str, Any] = {
                    "from": frm_s,
                    "to": to_s,
                    "rate": rate_s,
                    "coord_shift": {
                        "axis": shift.axis,
                        "step": shift.step,
                        "boundary": shift.boundary,
                    },
                }
                if name_s:
                    record["name"] = name_s
                transitions_expanded_out.append(record)
                continue

            routing = _routing_parts(
                frm_tokens=frm_tokens,
                to_tokens=to_tokens,
                source_only=source_only,
                ir_rate_raw=ir_rate_raw,
                axis_lookup=ax_lookup_dict,
                where=where,
            )
            if routing is not None:
                _check_routed_state(
                    frm_base,
                    frm_tokens,
                    state_axes=state_axes,
                    axis_lookup=ax_lookup_dict,
                    where=f"{where}.from={frm_s!r}",
                )
                _check_routed_state(
                    to_base,
                    to_tokens,
                    state_axes=state_axes,
                    axis_lookup=ax_lookup_dict,
                    where=f"{where}.to={to_s!r}",
                )
                _synthesize_routing(
                    parts=routing,
                    frm_base=frm_base,
                    to_base=to_base,
                    ir_rate_raw=ir_rate_raw,
                    masks=masks,
                    axes=axes,
                    shaped=shaped,
                    ax_lookup_dict=ax_lookup_dict,
                    cells_by_base=cells_by_base,
                    enum_cache=enumerate_template_cell_names_cache,
                    d_ir_reduce=d_ir_reduce,
                    d_ir_full=d_ir_full,
                    all_syms=all_syms,
                )
                routing_record: dict[str, Any] = {
                    "from": frm_s,
                    "to": to_s,
                    "rate": rate_s,
                    "routing": {
                        "axis": routing.axis,
                        "source_alias": routing.source_alias,
                        "target_alias": routing.target_alias,
                        "target_only": routing.source_alias is None,
                    },
                }
                if name_s:
                    routing_record["name"] = name_s
                transitions_expanded_out.append(routing_record)
                continue

            # Collect wildcard axes
            wildcard_axes: list[str] = []
            seen_wc: set[str] = set()
            for tok in frm_tokens + to_tokens:
                if isinstance(tok, WildcardToken) and tok.axis not in seen_wc:
                    wildcard_axes.append(tok.axis)
                    seen_wc.add(tok.axis)
            skip_shaped = set(shaped)
            # A reduction binding is local to the rate, not an additional
            # transition wildcard. Otherwise a pinned birth destination
            # receives the same reduced flux once per bound coordinate.
            expr_phs = _extract_placeholders_from_expr(
                rate_s, shaped_param_names=skip_shaped
            ) & _free_axes_in(ir_rate_raw, shaped={}, memo={})
            if name_s:
                expr_phs |= _extract_placeholders_from_expr(
                    name_s, shaped_param_names=skip_shaped
                )
            for ph in sorted(expr_phs):
                if ":" in ph or "=" in ph or ph in seen_wc:
                    continue
                if ph not in ax_lookup_dict:
                    raise InvalidRhsSpecError(
                        detail=(
                            f"transition placeholder {ph!r} references unknown axis"
                        )
                    )
                wildcard_axes.append(ph)
                seen_wc.add(ph)

            # Partition wildcard axes by where they appear, to decide whether
            # a template-uniform Reduce node can stand in for per-combo flow
            # accumulation on the destination side. The fully-expanded
            # ``d_ir_full`` always uses per-cell scalar names (needed by the
            # scalar engine and by per-cell fallback), but ``d_ir_reduce``
            # can carry a single Reduce per to-cell when wildcard axes
            # appear only on the ``from`` side — that lets the vectorizer
            # template-lift the to-template equation without tripping the
            # "multiple cells of buffer X co-occur" guard in
            # ``lift_cell_ir_to_template``.
            frm_wc_axes: list[str] = [
                tok.axis for tok in frm_tokens if isinstance(tok, WildcardToken)
            ]
            to_wc_axes: list[str] = [
                tok.axis for tok in to_tokens if isinstance(tok, WildcardToken)
            ]
            frm_wc_set = set(frm_wc_axes)
            to_wc_set = set(to_wc_axes)
            from_only_axes = [ax for ax in frm_wc_axes if ax not in to_wc_set]
            to_only_axes = [ax for ax in to_wc_axes if ax not in frm_wc_set]
            expr_only_axes = [
                ax
                for ax in wildcard_axes
                if ax not in frm_wc_set and ax not in to_wc_set and ax != time_axis_name
            ]
            pinned_tokens_from: list[PinnedToken] = [
                tok for tok in frm_tokens if isinstance(tok, PinnedToken)
            ]
            pinned_tokens_to: list[PinnedToken] = [
                tok for tok in to_tokens if isinstance(tok, PinnedToken)
            ]
            has_pinned = bool(pinned_tokens_from or pinned_tokens_to)
            # All pinned tokens must have a registered mask (discovered in
            # the normalize pre-pass) for the synthesized template-uniform
            # form to be expressible. If any mask is missing we conservatively
            # fall back to per-cell accumulation.
            pinned_masks_ok = all(
                (tok.axis, tok.coord) in masks
                for tok in (*pinned_tokens_from, *pinned_tokens_to)
            )
            # Synthesis combines: source side template-uniform ``-flow`` IR,
            # destination side template-uniform ``Reduce(sum_over)`` over
            # axes present on the from-template but absent from the
            # to-template, with one-hot mask multiplications collapsing
            # pinned-coord slabs. Fully pinned donors and source-only
            # inflows use the same masks; they need no wildcard donor axis.
            # An axis-less donor behaves like a fully pinned one.
            synthesize = (
                (source_only or not to_only_axes)
                and not expr_only_axes
                and pinned_masks_ok
                and (bool(from_only_axes) or has_pinned)
            )
            # Template-uniform non-synth fast-path. When the from-template
            # and the to-template have the same wildcard axis set and
            # there are no pinned tokens, no destination-only axes, and
            # no rate-only axes, every (from_cell, to_cell) combo of this
            # transition contributes the SAME ``rate * from_state``
            # template-form flow to its respective cell. Building that
            # IR once at the template level (``assignment={}``, with the
            # ``from`` reference as a ``Subscript`` carrying symbolic
            # ``AxisIndex(coord=None)`` slots) lets every cell of both
            # templates share the same IR by object identity, which
            # collapses the dominant per-cell ``inline_aliases`` /
            # ``unparse_ir`` / ``free_symbols`` work from O(n_state) to
            # O(n_template) on continuum specs (issue #145).
            tpl_uniform = (
                not synthesize
                and bool(frm_wc_axes)
                and frm_wc_set == to_wc_set
                and not from_only_axes
                and not to_only_axes
                and not expr_only_axes
                and not has_pinned
            )
            if (
                tpl_uniform
                and alias_base_set
                and _rate_references_alias(ir_rate_raw, alias_base_set)
            ):
                # Disable the fast-path when the rate references an
                # alias. The downstream alias-inline pass keys on
                # fully-pinned ``Sym("alias__axis_coord")`` references
                # (produced by per-combo ``expand_inline_templates`` with
                # a non-empty ``assignment``); a template-form
                # ``Subscript("alias", (AxisIndex(coord=None), ...))``
                # would slip through unresolved and break compilation.
                tpl_uniform = False
            tpl_neg_flow_full: Deferred[Expr] | None = None
            tpl_flow_full: Deferred[Expr] | None = None
            # Without a reduction the full form costs no more than the reduced form.
            rate_has_sum = any(isinstance(node, Reduce) for node in walk(ir_rate_raw))
            tpl_neg_flow_reduce: Expr | None = None
            tpl_flow_reduce: Expr | None = None
            tpl_rate_text: Deferred[str] | None = None
            if tpl_uniform:
                # Build template-form (axes symbolic) rate IR once.
                tpl_ir_rate_reduce = expand_inline_templates(
                    ir_rate_raw,
                    assignment={},
                    shaped_params=shaped,
                    axis_lookup=ax_lookup_dict,
                )
                tpl_ir_rate_full = Deferred(
                    partial(
                        expand_reduce_pointwise,
                        axes=axes,
                        shaped_params=shaped,
                        open_axes=ax_lookup_dict,
                        axis_coords=ax_lookup_dict,
                    ),
                    tpl_ir_rate_reduce,
                )
                # ``from`` reference as a template-form Subscript over the
                # from-template's wildcard axes.
                tpl_from_sub = Subscript(
                    name=frm_base,
                    indices=tuple(AxisIndex(axis=ax, coord=None) for ax in frm_wc_axes),
                )
                tpl_flow_full = Deferred(_flow_of, tpl_ir_rate_full, tpl_from_sub)
                tpl_flow_reduce = Apply(op="*", args=(tpl_ir_rate_reduce, tpl_from_sub))
                tpl_neg_flow_full = Deferred(_negative_of, tpl_flow_full)
                tpl_neg_flow_reduce = Apply(op="neg", args=(tpl_flow_reduce,))
                all_syms |= free_symbols(tpl_ir_rate_reduce)
                tpl_rate_text = Deferred(_unparse_rate, tpl_ir_rate_full)
            # Reduce bindings: from-template axes that need to be summed
            # away when evaluating the to-side. Always include from-pinned
            # axes (the mask inside the reduce filters to the pinned
            # slab) plus any from-wildcard axes absent from the to-side.
            reduce_bindings_axes = [
                *(ax for ax in frm_wc_axes if ax not in set(to_wc_axes)),
                *(t.axis for t in pinned_tokens_from),
            ]

            # Build wildcard combos
            if not wildcard_axes:
                combos: Iterable[tuple[str, ...]] = [()]
            else:
                coords_lists = [ax_lookup_dict[ph] for ph in wildcard_axes]
                combos = product(*coords_lists)

            # For the non-fast-path combo loop, the per-combo rate IR
            # only depends on the wildcard axes that actually appear in
            # ``ir_rate_raw``'s subscripts; combos differing only on
            # irrelevant axes yield identical rate IR (and identical
            # unparsed strings). Project the assignment onto those axes
            # and memoize ``expand_inline_templates`` /
            # ``expand_reduce_pointwise`` / ``unparse_ir`` /
            # ``free_symbols`` results so each unique projection pays the
            # cost once. For alias-bearing transitions on the COVID19_USA
            # continuum this collapses ~50k combos to a few hundred
            # unique keys (issue #145).
            rate_axes_used: list[str] = []
            if wildcard_axes and not tpl_uniform:
                wc_set_local = set(wildcard_axes)
                seen_axes = {
                    ix.axis
                    for sub in iter_subscripts(ir_rate_raw)
                    for ix in sub.indices
                    if ix.axis in wc_set_local
                }
                rate_axes_used = [a for a in wildcard_axes if a in seen_axes]
            rate_ir_reduce_memo: dict[tuple[str, ...], Expr] = {}
            rate_ir_full_memo: dict[tuple[str, ...], Deferred[Expr]] = {}
            rate_str_memo: dict[tuple[str, ...], Deferred[str]] = {}
            rate_syms_seen: set[tuple[str, ...]] = set()
            # ``render_selector`` is deterministic in the wildcard-token
            # coords for a given (base, tokens) pair; memoize by the
            # tuple of wildcard coords from the current assignment so
            # combos differing only on the *other* template's wildcards
            # share a single render (issue #145).
            from_name_memo: dict[tuple[str, ...], str] = {}
            to_name_memo: dict[tuple[str, ...], str] = {}
            # Precompute positions in ``combo`` for each axis subset
            # used downstream so we can build per-subset key tuples
            # directly from ``combo`` (indexing into the iterator
            # tuple) and avoid the per-combo ``dict(zip(...))`` cost
            # entirely on the hot path. The full ``assignment`` dict
            # is only materialized on memo misses or when the
            # transition has a ``name`` template (issue #145).
            wc_pos = {a: i for i, a in enumerate(wildcard_axes)}
            from_key_idx = tuple(wc_pos[a] for a in frm_wc_axes)
            to_key_idx = tuple(wc_pos[a] for a in to_wc_axes)
            rate_key_idx = tuple(wc_pos[a] for a in rate_axes_used)

            for combo in combos:
                # Build per-axis-subset keys directly from the combo
                # tuple without materializing an ``assignment`` dict.
                from_key = tuple(combo[i] for i in from_key_idx)
                from_name = None if source_only else from_name_memo.get(from_key)
                to_key = tuple(combo[i] for i in to_key_idx)
                to_name = to_name_memo.get(to_key)
                # ``assignment`` is only required on memo misses or for
                # the optional ``name`` template; lazy-build it.
                assignment: dict[str, str] | None = (
                    dict(zip(wildcard_axes, combo, strict=True)) if name_s else None
                )
                if not source_only and from_name is None:
                    assignment = assignment or dict(
                        zip(wildcard_axes, combo, strict=True)
                    )
                    from_name = render_selector(
                        frm_base, frm_tokens, assignment, axis_lookup=None
                    )
                    from_name_memo[from_key] = from_name
                if to_name is None:
                    assignment = assignment or dict(
                        zip(wildcard_axes, combo, strict=True)
                    )
                    to_name = render_selector(
                        to_base, to_tokens, assignment, axis_lookup=None
                    )
                    to_name_memo[to_key] = to_name
                if not source_only and from_name not in state_set:
                    raise InvalidRhsSpecError(
                        detail=f"{where}.from={from_name!r} not in state"
                        + _axes_hint(from_name, state_set)
                    )
                if to_name not in state_set:
                    raise InvalidRhsSpecError(
                        detail=f"{where}.to={to_name!r} not in state"
                        + _axes_hint(to_name, state_set)
                    )

                # Rate IR: template-substituted, Reduce nodes preserved.
                # In the ``tpl_uniform`` fast-path the template-form
                # rate IR was built once before the combo loop and is
                # shared by identity across all combos via
                # ``tpl_neg_flow_full`` / ``tpl_flow_full`` (etc.); we
                # therefore skip per-combo rate construction entirely.
                if tpl_uniform:
                    ir_rate_reduce: Expr = tpl_ir_rate_reduce
                else:
                    rate_key = tuple(combo[i] for i in rate_key_idx)
                    ir_rate_reduce, ir_rate_full, assignment = _rate_ir_for_combo(
                        rate_key=rate_key,
                        combo=combo,
                        wildcard_axes=wildcard_axes,
                        assignment=assignment,
                        ir_rate_raw=ir_rate_raw,
                        axes=axes,
                        shaped=shaped,
                        ax_lookup_dict=ax_lookup_dict,
                        ax_positions=ax_positions,
                        rate_ir_reduce_memo=rate_ir_reduce_memo,
                        rate_ir_full_memo=rate_ir_full_memo,
                    )

                # Build flow IR: rate * from_state. In the tpl_uniform
                # fast-path the per-cell ``Sym(from_name)`` reference is
                # replaced by a single shared ``Subscript`` over the
                # from-template's wildcard axes, and the resulting
                # ``flow_full`` / ``flow_reduce`` / negated forms are the
                # SAME IR object for every combo of this transition.
                flow_full: Expr | Deferred[Expr]
                flow_reduce: Expr
                neg_flow_full: Expr | Deferred[Expr] | None
                neg_flow_reduce: Expr | None
                if tpl_uniform:
                    flow_full = tpl_flow_full  # type: ignore[assignment]
                    flow_reduce = tpl_flow_reduce  # type: ignore[assignment]
                    neg_flow_full = tpl_neg_flow_full
                    neg_flow_reduce = tpl_neg_flow_reduce
                else:
                    neg_flow_full = None
                    neg_flow_reduce = None
                    if source_only:
                        flow_full = ir_rate_full
                        flow_reduce = ir_rate_reduce
                    else:
                        if from_name is None:
                            raise InvalidRhsSpecError(
                                detail=(
                                    "transition source is required when "
                                    "building non-source-only flow"
                                )
                            )
                        from_sym = Sym(name=from_name)
                        flow_full = Deferred(_flow_of, ir_rate_full, from_sym)
                        flow_reduce = Apply(op="*", args=(ir_rate_reduce, from_sym))
                        neg_flow_full = Deferred(_negative_of, flow_full)
                        neg_flow_reduce = Apply(op="neg", args=(flow_reduce,))

                # Accumulate: from_state gets -flow, to_state gets +flow.
                # When synthesizing template-uniform IR for this transition
                # (see post-loop block below), skip the per-combo appends
                # into BOTH ``d_ir_full`` and ``d_ir_reduce``. The synthesized
                # nodes installed after the combo loop carry the same total
                # contribution but are SHARED across all cells of the
                # template. Sharing collapses per-cell ``inline_aliases``
                # work from O(n_state) to O(n_template) when the per-cell
                # inline loop is passed a ``result_memo`` keyed on
                # ``id(expr)`` (issue #145).
                if synthesize:
                    # Synthesis installs template-uniform IR into ALL
                    # cells of both templates after the combo loop; the
                    # per-combo (pinned-slab-only) names from
                    # ``render_selector`` would miss non-pinned cells
                    # whose mask-multiplied contribution is 0.
                    pass
                else:
                    if not source_only:
                        if (
                            from_name is None
                            or neg_flow_full is None
                            or neg_flow_reduce is None
                        ):
                            raise InvalidRhsSpecError(
                                detail=(
                                    "transition bookkeeping error while "
                                    "building signed flow contributions"
                                )
                            )
                        d_ir_full[from_name].append(neg_flow_full)
                        d_ir_reduce[from_name].append(neg_flow_reduce)
                    d_ir_full[to_name].append(flow_full)
                    d_ir_reduce[to_name].append(flow_reduce)

                # Collect rate symbols (alias Syms kept unresolved). Skip
                # in the tpl_uniform fast-path where this was hoisted out
                # of the combo loop. The set of free symbols of
                # ``ir_rate_full`` depends only on the projected rate
                # assignment, so visit each unique key once.
                if not tpl_uniform and rate_key not in rate_syms_seen:
                    rate_syms_seen.add(rate_key)
                    all_syms |= free_symbols(ir_rate_reduce)

                # Build expanded transition dict for meta["transitions"].
                # In the tpl_uniform fast-path the rate string is the
                # same for every combo (axes symbolic), so reuse the
                # pre-rendered ``tpl_rate_string`` instead of unparsing
                # per combo. Otherwise, memoize unparsing by the rate
                # projection key (same projected assignment -> same
                # rate IR -> same string).
                if tpl_uniform:
                    rate_text = cast("Deferred[str]", tpl_rate_text)
                else:
                    rate_text = _memoize_unparse(rate_key, rate_str_memo, ir_rate_full)
                tr_out: dict[str, Any] = dict(tr_valid)
                tr_out.pop(ORIGIN_KEY, None)
                tr_out["from"] = None if source_only else from_name
                tr_out["to"] = to_name
                if not rate_has_sum:
                    tr_out["rate"] = rate_text()
                if name_s:
                    if substitution_plan is None:
                        substitution_plan = _prepare_template_substitutions(
                            template_map, shaped=shaped
                        )
                    tr_out["name"] = _apply_template_substitutions(
                        name_s,
                        assignment=assignment or {},
                        template_map=template_map,
                        shaped_params=shaped,
                        axis_lookup=ax_lookup_dict,
                        _prepared=substitution_plan,
                    )
                if rate_has_sum:
                    tr_out = TransitionRecord(tr_out, rate_text)
                transitions_expanded_out.append(tr_out)

            # Synthesize template-uniform IR for this transition when the
            # source-template's wildcard axes (possibly with pinned-coord
            # selectors handled by one-hot masks) admit a uniform
            # representation. See ``_synthesize_template_uniform``.
            if synthesize:
                _synthesize_template_uniform(
                    frm_base=None if source_only else frm_base,
                    frm_tokens=frm_tokens,
                    to_base=to_base,
                    to_tokens=to_tokens,
                    pinned_tokens_from=pinned_tokens_from,
                    pinned_tokens_to=pinned_tokens_to,
                    ir_rate_raw=ir_rate_raw,
                    masks=masks,
                    reduce_bindings_axes=reduce_bindings_axes,
                    axes=axes,
                    shaped=shaped,
                    ax_lookup_dict=ax_lookup_dict,
                    cells_by_base=cells_by_base,
                    enum_cache=enumerate_template_cell_names_cache,
                    d_ir_reduce=d_ir_reduce,
                    d_ir_full=d_ir_full,
                    all_syms=all_syms,
                )

    # Cells whose transition participation is identical end up with
    # identical term lists by identity (same shared synth_to /
    # synth_neg / flow IR objects). Dedup the outer Apply by the tuple
    # of term ids so downstream identity-keyed memos (unparse_ir,
    # free_symbols, inline_aliases) see one wrapper instead of one
    # per cell. Issue #145.
    full_cells: dict[tuple[int, ...], Deferred[Expr]] = {}
    sum_dedup_reduce: dict[tuple[int, ...], Expr] = {}

    def _sum_terms(
        terms: list[Expr],
        dedup: dict[tuple[int, ...], Expr],
    ) -> Expr:
        if not terms:
            return Literal(value=0.0)
        if len(terms) == 1:
            return terms[0]
        key = tuple(id(t) for t in terms)
        cached = dedup.get(key)
        if cached is not None:
            return cached
        node: Expr = Apply(op="+", args=tuple(terms))
        dedup[key] = node
        return node

    def _full_cell(name: str) -> Deferred[Expr]:
        terms = tuple(d_ir_full[name])
        return full_cells.setdefault(
            tuple(id(term) for term in terms), Deferred(_sum_of_terms, terms)
        )

    equations_ir_pre = _LazyCells(
        tuple(_full_cell(s) for s in state_expanded), _read_deferred
    )
    equations_ir_reduce_pre = tuple(
        _sum_terms(d_ir_reduce[s], sum_dedup_reduce) for s in state_expanded
    )
    return equations_ir_pre, equations_ir_reduce_pre, transitions_expanded_out, all_syms


def _axes_hint(name: str | None, states: Collection[str]) -> str:
    """Explain a state that was named without its axes.

    Returns:
        Text for the end of an error message, or nothing.
    """
    if any(state.startswith(f"{name}__") for state in states):
        return f"; {name!r} has axes, so write them in brackets"
    return ""


def normalize_transitions_rhs(  # ruff: ignore[complex-structure, too-many-branches, too-many-locals, too-many-statements]
    spec: Mapping[str, Any],
) -> TransitionsRhs:
    """Normalize a transition-based RHS specification (diagram/hazard semantics).

    Returns:
        Backend-facing normalized RHS representation for the transitions kind.

    Raises:
        InvalidRhsSpecError: If validation fails.
    """
    spec = _lower_sparse_routing(apply_default_axes(spec))
    state_raw = _ensure_str_list(spec.get("state"), name="state")
    if len(state_raw) != len(set(state_raw)):
        raise InvalidRhsSpecError(detail="state contains duplicate names")

    transitions_raw = spec.get("transitions")
    if transitions_raw is None:
        transitions_raw = []
    elif isinstance(transitions_raw, list):
        for idx, tr in enumerate(transitions_raw):
            if not isinstance(tr, _MappingABC):
                raise InvalidRhsSpecError(
                    detail=f"transitions[{idx}] must be a mapping"
                )
        # Copy each entry: time-axis stripping rewrites rates in place.
        # Stamp each with its spec position for reaction coverage records.
        transitions_raw = [
            {**tr, ORIGIN_KEY: f"transitions[{idx}]"}
            for idx, tr in enumerate(transitions_raw)
        ]
        _hoist_coord_shift_rates(transitions_raw)
    else:
        raise InvalidRhsSpecError(detail="transitions must be a list")

    time_axis_name = _resolve_time_axis_name(spec)
    axes_meta = _normalize_axes(spec.get("axes"), time_axis_name=time_axis_name)

    meta_parts = _normalize_common_meta(
        spec,
        axis_names={"subgroup"} | {ax["name"] for ax in axes_meta},
        state_set=None,
        operator_states=state_raw,
        axes=axes_meta,
    )

    meta: dict[str, Any] = {
        "transitions": transitions_raw,
        "axes": axes_meta,
        "kernels": meta_parts[2],
        "operators": meta_parts[3],
    }
    if "sparse_routing" in spec:
        meta["op_system_sparse_routing"] = spec["sparse_routing"]
        meta["op_system_sparse_edge_axes"] = tuple(
            item["edge_axis"] for item in spec["sparse_routing"].values()
        )
    meta["op_system_may_have_history"] = _may_have_history(spec)
    meta.update({
        k: spec[k] for k in ("sources", "couplings", "constraints") if k in spec
    })

    chain_block = spec.get("chain")
    if chain_block:
        if not isinstance(chain_block, list):
            raise InvalidRhsSpecError(detail="chain must be a list if provided")
        _apply_transition_chains(
            chains=chain_block,
            state_raw=state_raw,
            transitions_raw=transitions_raw,
            state_set=set(state_raw),
        )

    state_expanded, state_template_map = _expand_state_templates(
        state_raw, axes=axes_meta
    )
    if len(state_expanded) != len(set(state_expanded)):
        raise InvalidRhsSpecError(detail="expanded state contains duplicates")

    _validate_bare_template_references(
        state_raw,
        state_expanded,
        chain(
            (
                (f"aliases[{key!r}]", value)
                for key, value in (meta_parts[0] or {}).items()
            ),
            (
                (f"{tr.get(ORIGIN_KEY, f'transitions[{index}]')}.rate", tr.get("rate"))
                for index, tr in enumerate(transitions_raw)
                if isinstance(tr, _MappingABC)
            ),
        ),
    )

    # Pre-scan raw aliases + transition rates for shaped-parameter references.
    axis_lookup_dict: dict[str, list[str]] = build_axis_lookup(axes_meta)
    coordinate_values = CoordinateValues(axes_meta)
    coordinate_values.rewrite_mapping(meta_parts[0], where="aliases")
    for index, tr in enumerate(transitions_raw):
        if isinstance(tr, dict) and isinstance(tr.get("rate"), str):
            where = str(tr.get(ORIGIN_KEY, f"transitions[{index}]"))
            tr["rate"] = coordinate_values.rewrite(tr["rate"], where=f"{where}.rate")
    aliases_raw_map = meta_parts[0] or {}
    name_blocklist = (
        {parse_selector(s)[0] for s in state_raw}
        | set(state_expanded)
        | {parse_selector(_normalize_bracket_key(k))[0] for k in aliases_raw_map}
        | set(aliases_raw_map.keys())
    )
    raw_expressions: list[str] = [
        v for v in aliases_raw_map.values() if isinstance(v, str)
    ]
    for tr in transitions_raw:
        if isinstance(tr, _MappingABC):
            r = tr.get("rate")
            if isinstance(r, str):
                raw_expressions.append(r)
            n = tr.get("name")
            if isinstance(n, str):
                raw_expressions.append(n)
    shaped_params = _scan_shaped_param_refs(
        raw_expressions,
        name_blocklist=name_blocklist,
        axis_lookup=axis_lookup_dict,
    )
    _reject_legacy_time_varying_field(spec)
    shaped_params, time_varying_full = _partition_time_varying_shaped(
        shaped_params,
        time_axis_name=time_axis_name,
        axis_lookup=axis_lookup_dict,
    )
    meta.update(
        _normalize_time_metadata(
            spec,
            time_axis_name=time_axis_name,
            axes_meta=axes_meta,
            time_varying_params=time_varying_full,
        )
    )
    if time_varying_full:
        if isinstance(meta_parts[0], dict):
            _strip_time_axis_in_mapping(
                meta_parts[0],
                tv_full_axes=time_varying_full,
                time_axis_name=time_axis_name,
            )
        for tr in transitions_raw:
            if not isinstance(tr, _MappingABC):
                continue
            r = tr.get("rate")
            if isinstance(r, str):
                tr["rate"] = _strip_time_axis_in_expr(  # type: ignore[index]
                    r,
                    tv_full_axes=time_varying_full,
                    time_axis_name=time_axis_name,
                )
            n = tr.get("name")
            if isinstance(n, str):
                tr["name"] = _strip_time_axis_in_expr(  # type: ignore[index]
                    n,
                    tv_full_axes=time_varying_full,
                    time_axis_name=time_axis_name,
                )

    aliases_ir_map, aliases_ir_reduce_map, alias_template_map = (
        _build_aliases_ir_from_raw(
            aliases_raw_map,
            axes=axes_meta,
            shaped_params=shaped_params,
            axis_lookup=axis_lookup_dict,
            state_axes=template_layouts(state_template_map),
        )
    )
    template_map_all = {**state_template_map, **alias_template_map}

    state_set = set(state_expanded)
    # Collect alias symbols from IR. Walk the Reduce-folded map (same
    # inlined symbol set as the full-expansion map but vastly smaller
    # on continuum specs) and share an id-keyed memo across per-cell
    # entries that share subtrees by identity (issue #145).
    all_syms: set[str] = set()
    fs_memo: dict[int, frozenset[str]] = {}
    for alias_expr in aliases_ir_reduce_map.values():
        all_syms |= free_symbols(alias_expr, memo=fs_memo)

    _apply_coord_shifts(
        transitions_raw=transitions_raw,
        state_expanded=state_expanded,
        axes=axes_meta,
        state_template_map=state_template_map,
    )

    if not transitions_raw:
        raise InvalidRhsSpecError(
            detail="transitions must be non-empty after applying chain expansion"
        )

    # Build equations and collect expanded transitions in one IR-native pass
    pinned_mask_names, pinned_mask_values = _discover_pinned_token_masks(
        transitions_raw, axis_lookup=axis_lookup_dict
    )
    shift_axes, shift_values = _discover_coord_shift_constants(
        transitions_raw, axis_lookup=axis_lookup_dict
    )
    # Routing reactions mask their no-op diagonal (see op_system._reactions).
    for tr in transitions_raw:
        offdiag_axis = routing_offdiag_axis(tr) if isinstance(tr, dict) else None
        # ``_routing_parts`` reports an axis that is not declared.
        if offdiag_axis is None or offdiag_axis not in axis_lookup_dict:
            continue
        n_coords = len(axis_lookup_dict[offdiag_axis])
        offdiag_name = offdiag_constant_name(offdiag_axis)
        shift_axes[offdiag_name] = (offdiag_axis, offdiag_axis)
        shift_values[offdiag_name] = tuple(
            tuple(0.0 if i == j else 1.0 for j in range(n_coords))
            for i in range(n_coords)
        )
    shift_axes.update(coordinate_values.axes)
    shift_values.update(coordinate_values.values)
    if pinned_mask_values or shift_values:
        # Register one-hot masks, coordinate values and shift matrices as
        # shaped params so the vectorizer's extra-param-buffers plumbing
        # assembles them at eval time; stash the actual values under ``meta``
        # so ``compile_rhs`` can inject them into the eval_fn's ``params``.
        for (axis, _coord), mask_name in pinned_mask_names.items():
            shaped_params[mask_name] = (axis,)
        shaped_params.update(shift_axes)
        meta["op_system_synth_constants"] = {**pinned_mask_values, **shift_values}

    declared_state_axes = {
        base: tuple(tok.axis for tok in tokens)
        for state_s in state_raw
        for base, tokens in (parse_selector(state_s),)
    }
    equations_ir_pre_inline, equations_ir_reduce, transitions_expanded, rate_syms = (
        _build_transition_equations_ir(
            transitions_raw,
            state_set=state_set,
            state_expanded=state_expanded,
            axes=axes_meta,
            axis_lookup=axis_lookup_dict,
            template_map=template_map_all,
            state_axes=declared_state_axes,
            shaped_params=shaped_params,
            mask_names=pinned_mask_names,
            time_axis_name=time_axis_name,
            alias_bases={
                parse_selector(_normalize_bracket_key(k))[0] for k in aliases_raw_map
            },
        )
    )
    all_syms |= rate_syms

    reactions_ir, reaction_gaps_ir = build_reaction_artifacts_ir(
        transitions_raw,
        axes=axes_meta,
        axis_lookup=axis_lookup_dict,
        shaped_params=shaped_params,
        time_axis_name=time_axis_name,
        aliases_raw=aliases_raw_map,
        state_axes=declared_state_axes,
    )

    _maybe_attach_initial_state(
        meta,
        spec.get("initial_state"),
        axes=axes_meta,
        template_map=template_map_all,
    )

    meta["shaped_params"] = tuple(sorted(shaped_params.items()))
    meta["time_axis"] = time_axis_name
    meta["time_varying_params"] = tuple(sorted(time_varying_full.items()))

    if factorize_axes := _normalize_factorize_axes(
        spec.get("factorize_axes"), axis_names=[ax["name"] for ax in axes_meta]
    ):
        meta["factorize_axes"] = factorize_axes

    shaped_set = set(shaped_params)
    time_varying_set = set(time_varying_full)
    axis_name_set = set(axis_lookup_dict)
    template_base_set = {parse_selector(k)[0] for k in template_map_all}
    eqs_tuple = _derive_equation_strings_lazy(equations_ir_pre_inline)
    # Inline aliases directly into the per-cell IR we already built in
    # ``_build_transition_equations_ir`` rather than re-parsing the
    # round-tripped equation strings. Avoids 73k x ``parse_expr_to_ir``
    # plus a redundant IR rebuild on large continuum specs (issue #145).
    # ``aliases_ir_map`` is already fully alias-inlined inside
    # ``_build_aliases_ir_from_raw`` so cycle detection is redundant here.
    #
    # The dominant cost on large specs is the per-cell ``inline_aliases``
    # call. Because synthesized transitions install the SAME ``synth_to`` /
    # ``synth_neg`` IR object into every cell of a template, the *terms*
    # of the per-cell sum are shared across many cells even though the
    # outer ``Apply(op="+", ...)`` wrapper is unique per cell. Inlining
    # term-by-term with a shared ``result_memo`` keyed on ``id(term)``
    # collapses the alias-substitution work from O(n_state) to
    # O(n_unique_terms) (issue #145).
    # Both memos key ``id()`` of terms owned by ``equations_ir_pre_inline``,
    # which outlives them -- the invariant that makes an identity key sound
    # (issue #200). Passing a freshly-built expression to either would
    # silently return another expression's inlined result.
    alias_inline_memo = _InlineMemo()
    alias_inline_result_memo: dict[int, Expr] = {}

    def _inline_one(expr: Expr) -> Expr:
        return inline_aliases(
            expr,
            aliases_ir_map,
            memo=alias_inline_memo,
            skip_cycle_check=True,
            result_memo=alias_inline_result_memo,
        )

    # Dedup the post-inline outer Apply by tuple of arg ids so cells
    # whose inlined-term tuple is identical share one wrapper, letting
    # downstream identity-keyed memos (e.g. unparse_ir) cache the
    # rendered string once per unique equation. Issue #145.
    apply_plus_dedup: dict[tuple[int, ...], Expr] = {}
    # The upstream ``sum_dedup_full`` collapses ``equations_ir_pre_inline``
    # to a handful of unique outer Apply objects shared across many
    # cells (e.g. 7 unique exprs across 72,828 cells on the COVID19_USA
    # continuum spec). Cache the per-expr inlined result by ``id(expr)``
    # so we skip the per-term ``_inline_one`` calls entirely on cache
    # hits -- this collapses ~1.9M memo-hit calls to ~7 real inlines
    # plus 72k dict lookups (issue #145).
    outer_inline_memo: dict[int, Expr] = {}

    def _inline_outer(expr: Expr) -> Expr:
        """Run alias-inlining for one outer equation expression.

        Returns:
            The inlined expression (possibly the original ``expr`` when no
            inlining was needed).
        """
        if isinstance(expr, Apply) and expr.op == "+":
            new_args = tuple(_inline_one(a) for a in expr.args)
            if all(n is o for n, o in zip(new_args, expr.args, strict=True)):
                return expr
            dedup_key = tuple(id(a) for a in new_args)
            cached_apply = apply_plus_dedup.get(dedup_key)
            if cached_apply is None:
                cached_apply = Apply(op="+", args=new_args)
                apply_plus_dedup[dedup_key] = cached_apply
            return cached_apply
        return _inline_one(expr)

    def _inline_cell(expr: Expr) -> Expr:
        if not aliases_ir_map:
            return expr
        if id(expr) not in outer_inline_memo:
            old_limit = sys.getrecursionlimit()
            with _raise_recursion_limit(max(old_limit, 10_000), old_limit):
                try:
                    outer_inline_memo[id(expr)] = _inline_outer(expr)
                except (ValueError, RecursionError):
                    outer_inline_memo[id(expr)] = expr
        return outer_inline_memo[id(expr)]

    # The vectorized path reads a few cells only, and a sum in an alias has one term
    # for each summed coordinate in each cell, so cells are built when they are read.
    # The sequence keeps the expressions whose ``id`` the memos use.
    equations_ir_built = _LazyCells(
        tuple(range(len(equations_ir_pre_inline))),
        lambda index, _: _inline_cell(equations_ir_pre_inline[index]),
    )
    param_names = _sorted_unique(
        sym
        for sym in all_syms
        if sym not in state_set
        and sym not in aliases_ir_map
        and sym not in shaped_set
        and sym not in time_varying_set
        and sym not in axis_name_set
        and sym not in template_base_set
        and sym not in _SHAPED_PARAM_BUILTIN_NAMES
    )

    state_templates = _build_state_templates(
        state_raw,
        axes=axes_meta,
        state_template_map=state_template_map,
        state_expanded=state_expanded,
    )
    meta.update(
        _state_declaration_metadata(
            spec.get("state_metadata"),
            templates=state_templates,
            axes=axes_meta,
            state_axes=meta_parts[1],
        )
    )
    normalized = TransitionsRhs(
        reactions_ir=reactions_ir,
        reaction_gaps_ir=reaction_gaps_ir,
        state_names=tuple(state_expanded),
        equations=eqs_tuple,
        # Rendered when read, so not with the memo of the equations: it is keyed by the
        # ``id`` of expressions that no longer exist then.
        aliases=_derive_alias_strings(aliases_ir_map, aliases_ir_map),
        param_names=param_names,
        all_symbols=frozenset(all_syms | set(aliases_ir_map.keys())),
        meta={**meta, "transitions": transitions_expanded},
        state_templates=state_templates,
        shaped_params=tuple(sorted(shaped_params.items())),
        time_varying_params=tuple(sorted(time_varying_full.items())),
        aliases_ir=aliases_ir_map,
        equations_ir=equations_ir_built,
        aliases_ir_reduce=aliases_ir_reduce_map,
        equations_ir_reduce=equations_ir_reduce,
        alias_templates=_build_alias_templates(
            aliases_raw_map,
            axes=axes_meta,
            alias_template_map=alias_template_map,
        ),
    )
    return _finish_observables(normalized, spec)
