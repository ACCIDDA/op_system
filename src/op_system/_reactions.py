"""op_system._reactions.

Per-transition ("reaction") compiled artifacts for ``kind: transitions``
specs.

The deterministic RHS path (``_normalize._build_transition_equations_ir``)
deliberately discards per-transition identity: every transition's flow
contribution is folded into a per-state accumulator and summed into one
combined ``d(state)/dt`` expression, with heavy identity-based sharing and
deduplication that makes reconstructing
per-transition structure from the summed equations impractical (a shared
``Expr`` object can legitimately serve many transitions/cells at once).

This module builds a SEPARATE, independent artifact instead of trying to
extend that hot path: for every *named* transition whose ``to``-side
wildcard axes are a subset of its ``from``-side wildcard axes (i.e. no
axis is "created" transitioning from -> to, and the rate expression
doesn't reference any free axis outside that set), it captures:

- a template-form propensity expression, shaped like the ``from``-side
  template (one independent rate per source cell), and
- lightweight axis bookkeeping (which ``from``-axes get pinned to a fixed
  ``to``-coordinate, which get summed away) describing how a firing event
  at a given source cell maps onto the destination state.

This is deliberately narrower than the full transitions grammar (no
``to``-side axis not present on ``from``, no rate expression referencing
a free axis absent from ``from``) -- see ``docs`` / the originating issue for
why: a stochastic/CTMC consumer needs "how many independent source cells
are firing, and where does each firing land", which these excluded shapes
don't have a well-defined answer for without design work beyond this
artifact's scope. Transitions outside this scope are simply omitted from
the artifact tuple, not an error -- mirrors how ``history_requirements``
is built opportunistically elsewhere in this package.

Routing (``X[imm:i] -> X[imm:j]``) and target-only fan-out
(``I[age] -> X[age, imm:j]``) transitions ARE in scope: their routed target
coordinate becomes a trailing channel dimension (``routed_axes``), so every
firing still has one source cell and one destination cell.

``from: null`` SOURCE-ONLY transitions (an exogenous hazard with no
compartment to deplete -- e.g. cross-district case importation) ARE in
scope: unlike the narrowing above, a source-only transition's firing-cell
count has a perfectly well-defined answer -- one independent Poisson
process per DESTINATION cell, with no source population to bound it
against. ``from_base`` is ``None`` and ``from_axes``/``full_axes`` are
taken from the ``to``-side template instead of a nonexistent ``from``-side
one; see ``ReactionArtifactIR``'s own field docs.

Axis-wide ``coord_shift`` transitions are also in scope, as ONE templated
reaction per state template rather than one pinned reaction per coordinate
pair: the shifted axis varies with the firing cell and is published in
``offsets`` -- the destination coordinate is the source coordinate plus the
step. It is in neither ``to_axes`` nor ``pinned``.

Axes bound inside ``sum_over`` / ``apply_along`` and literal coordinate
indices do not create free channel dimensions. A source-only renewal
flux reduced over age can therefore target a pinned youngest-age cell:
one scalar hazard, with no donor depletion. Any remaining free axes
must belong to the destination's wildcard set.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import starmap
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from op_system._axes import _normalize_bracket_key
from op_system._errors import InvalidRhsSpecError
from op_system._helpers import _get_required_str
from op_system._infer_reactants import (
    REACTANTS_AUTO,
    NotInferableError,
    StateReference,
    elasticity_order,
    infer_state_factors,
    may_read_state,
    state_dependencies,
)
from op_system._ir import (
    Apply,
    AxisIndex,
    AxisKind,
    Expr,
    Reduce,
    Subscript,
    Sym,
    _map_children,
    free_symbols,
    iter_subscripts,
    parse_expr_to_ir,
    unparse_ir,
    walk,
)
from op_system._ir_expand import expand_reduce_pointwise
from op_system._ir_templates import _free_axes_in, expand_inline_templates
from op_system._normalize_chains import (
    COORD_SHIFT_KEY,
    ORIGIN_KEY,
    _AxisShift,
    coord_shift_constant_names,
)
from op_system._reduced_axes import bind_reduced_axes, transition_axes
from op_system._templates import (
    PinnedToken,
    WildcardToken,
    parse_selector,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping


@dataclass(frozen=True, slots=True)
class ReactionReactantIR:
    """Array-neutral molecular reactant metadata for one reaction channel.

    ``state_axes`` are the selector axes that vary with the enclosing
    reaction channel. ``pinned`` carries fixed coordinates for the remaining
    axes in ``full_axes``. ``order`` is molecular order, independent of the
    reaction's net stoichiometric change, so catalytic reactants are retained.
    """

    state_base: str
    state_axes: tuple[str, ...]
    full_axes: tuple[str, ...]
    pinned: tuple[tuple[str, str], ...]
    order: int


@dataclass(frozen=True, slots=True)
class ReactionArtifactIR:
    """Normalize-time record for one in-scope named transition.

    Attributes:
        name: The transition's own ``name:`` (required -- unnamed
            transitions are never included).
        from_base: State base name the reaction depletes, or ``None`` for a
            SOURCE-ONLY (``from: null``) transition -- an exogenous
            hazard (e.g. cross-district case importation) with no
            compartment to deplete, only a ``to_base`` to increment. A
            consumer must special-case ``from_base is None`` (skip every
            depletion/clamp step; only the ``to_base`` scatter applies) --
            see ``run_hybrid_ctmc`` in diphtheria_outbreakvacc.
        from_axes: Wildcard axes of the ``from`` template, in declaration
            order -- this is the shape of the compiled propensity. For a
            source-only transition (no ``from`` template to speak of),
            this is instead the ``to`` template's own wildcard axes: the
            propensity is one independent hazard per DESTINATION cell,
            with no source population to multiply by.
        full_axes: EVERY axis of ``from_base``'s true (unreduced) template,
            in declaration order, whether wildcard or pinned on this
            transition's ``from``-side selector -- i.e. ``from_axes`` plus
            any axis this transition pins on the from-side (e.g. a
            vaccination-dose-progression transition pinned at
            ``vax=unvaccinated`` on ``from``). Used to correctly reference
            ``from_base``'s true shape (see ``propensity_ir_full``) and,
            by a consumer, to build a complete scatter-target index into
            ``to_base`` (assumed to share this same axis order -- see
            ``run_hybrid_ctmc`` in diphtheria_outbreakvacc for the one
            current consumer's validation of that assumption). For a
            source-only transition this is the ``to`` template's own full
            axis order (there is no ``from`` template at all).
        to_base: State base name the reaction replenishes.
        to_axes: Wildcard axes of the ``to`` template, in declaration
            order. Always a subset of ``from_axes`` (enforced at build
            time) -- axes in ``from_axes`` but not here are summed away
            when a firing event is scattered onto the destination.
        pinned: ``(axis, coord)`` pairs for every axis pinned on the
            ``to``-side selector -- both axes that are wildcard on
            ``from`` and pinned on ``to`` (a "collapse to a fixed target"
            transition, e.g. recovery landing in a single ``vax=full``
            stratum regardless of the firing cell's own vax value) and
            axes that are ALSO pinned on ``from`` (a "point-to-point"
            transition between two specific coordinates on the same axis,
            e.g. ``vax=unvaccinated -> vax=partial`` dose progression --
            not a collapse, just a fixed single-cell shift, but the
            scatter target still needs this axis's coordinate fixed).
        from_pinned: ``(axis, coord)`` pairs for every axis pinned on the
            ``from``-side selector -- i.e. every axis in ``full_axes`` but
            not ``from_axes``. Distinct from ``pinned``: for a
            point-to-point transition, the same axis appears in both, but
            with DIFFERENT coordinates (e.g. ``vax=unvaccinated`` here vs.
            ``vax=partial`` in ``pinned``). A consumer needs this to know
            which single coordinate of ``from_base``'s true shape to
            deplete -- the compiled ``propensity_fn`` already reads from
            this coordinate internally (see ``propensity_ir_full``), but
            that isn't otherwise visible from the propensity array's own
            shape (``from_axes``), which carries no trace of it. Always
            ``()`` for a source-only transition (nothing to deplete, so
            nothing to pin on a from-side that doesn't exist).
        rate_ir_full: Template-form per-capita RATE IR (axes symbolic,
            Reduce nodes resolved) -- the bare rate expression as written
            in the transition's ``rate:`` field, kept for display/
            debugging. NOT what gets compiled as the propensity (see
            ``propensity_ir_full``).
        rate_string: Unparsed ``rate_ir_full``, for display/debugging.
        propensity_ir_full: Template-form PROPENSITY IR -- ``rate *
            from_state`` for a normal transition, matching the standard
            CTMC/tau-leaping per-cell hazard definition. For a
            source-only transition there is no ``from_state`` to
            multiply by, so this is just ``rate`` itself -- the hazard
            IS the rate, one independent Poisson process per destination
            cell (a genuine exogenous/immigration-style process). This is
            what compile-time lowering compiles.
        propensity_ir_reduce: Same, with Reduce nodes preserved (for the
            vector compile path, consistent with the rest of this
            package).
        reactants: Molecular reactants aligned to each expanded reaction
            channel. Orders are independent of net stoichiometric change.
        reactants_complete: Whether ``reactants`` covers every state the
            propensity reads: declared explicitly, inferred by
            ``reactants: auto``, or a consumed source whose rate reads no
            state. When false, op_system only supplies the consumed-source
            fallback and consumers must not assume catalytic reactants are
            absent.
        offsets: ``(axis, step)`` pairs for an axis-wide ``coord_shift``.
            Each axis is in ``from_axes`` but in neither ``to_axes`` nor
            ``pinned``: a firing at source index ``k`` lands at ``k + step``.
            A destination off the axis means the unit leaves the system;
            under ``boundary: stay`` the propensity is zero for those
            sources, so they never fire. Empty for every other reaction.
        to_full_axes: Every axis of ``to_base``'s template, in declaration
            order. It differs from ``full_axes`` when the source and target
            templates have different axes, for example an axis-less source
            depositing into a pinned cell of a templated state, or a
            templated source collapsing into an axis-less one.
        routed_axes: Target axes whose coordinate is a trailing propensity
            dimension, for routing (``X[imm:i] -> X[imm:j]``) and target-only
            fan-out (``I[age] -> X[age, imm:j]``) transitions. The propensity
            is shaped ``from_axes + routed_axes``: one channel per source
            cell and target coordinate. A routed axis is in neither
            ``to_axes`` nor ``pinned``.
        dependencies: Every state selection the propensity reads, aligned
            to the channels like ``reactants`` (each ``order`` is 1), for a
            ``reactants: auto`` rate that is not a single product of states.
            A reduction contributes one pinned entry per coordinate. Empty
            otherwise.
        propensity_order: Whole-number bound on the propensity's total
            elasticity, ``sum_i |d log a / d log x_i|``, published with
            ``dependencies``. ``None`` otherwise.
        dependencies_complete: Whether ``dependencies`` and
            ``propensity_order`` describe the propensity's whole state
            dependence. ``reactants_complete`` stays false for these
            reactions, so a consumer that does not understand dependencies
            refuses adaptive tau-leaping instead of misreading them.
    """

    name: str
    from_base: str | None
    from_axes: tuple[str, ...]
    full_axes: tuple[str, ...]
    to_base: str
    to_axes: tuple[str, ...]
    pinned: tuple[tuple[str, str], ...]
    from_pinned: tuple[tuple[str, str], ...]
    rate_ir_full: Expr
    rate_string: str
    propensity_ir_full: Expr
    propensity_ir_reduce: Expr
    reactants: tuple[ReactionReactantIR, ...]
    reactants_complete: bool
    offsets: tuple[tuple[str, int], ...] = ()
    origin: str = ""
    from_selector: str | None = None
    to_selector: str = ""
    to_full_axes: tuple[str, ...] | None = None
    routed_axes: tuple[str, ...] = ()
    dependencies: tuple[ReactionReactantIR, ...] = ()
    propensity_order: int | None = None
    dependencies_complete: bool = False


@dataclass(frozen=True, slots=True)
class ReactionGap:
    """Model dynamics that publish no compiled reaction artifact.

    A consumer that executes only ``CompiledRhs.reactions`` (for example a
    pure stochastic simulation) silently loses these dynamics. An empty
    ``CompiledRhs.reaction_gaps`` means every transition has an artifact.

    Attributes:
        origin: Where the dynamics come from in the spec, such as
            ``transitions[2]``, ``chain[0].forward[1]``, or ``equations``
            for an ``expr`` spec.
        name: The transition's ``name``, or ``None`` when it has none.
        source: The transition's ``from`` selector, or ``None`` for a
            source-only transition or an ``expr`` spec.
        target: The transition's ``to`` selector, or ``None`` for an
            ``expr`` spec.
        reason: Why no artifact exists:

            - ``unnamed``: the transition has no ``name``.
            - ``target_axis_not_on_source``: ``to`` has a wildcard axis
              that ``from`` lacks.
            - ``rate_axis_out_of_scope``: the rate has a free axis outside
              the reaction's channel axes.
            - ``unsupported_layout``: the compiled RHS has no vectorized
              state layout to index propensities against.
            - ``unresolved_alias``: the rate still references an alias
              after inlining: one on a reference cycle, a templated alias
              referenced by bare name, or a declaration out of scope for
              inlining.
            - ``compile_failed``: the propensity could not be lowered or
              its coordinates could not be resolved.
            - ``gauge_fix_requires_jump_contract``: equation/output covariance
              does not verify a jump process's distribution. Gauge-fixed models
              omit reaction exports until a separate jump contract is supplied.
            - ``scheduled_state_maps``: static impulses need an impulse-aware
              solver; reaction callbacks alone omit these state changes.
            - ``expr_spec``: an ``expr`` spec, whose equations are not
              decomposed into transitions.
    """

    origin: str
    name: str | None
    source: str | None
    target: str | None
    reason: str


def _transition_gap(tr_map: Mapping[str, Any], reason: str) -> ReactionGap:
    """Describe one normalized transition that publishes no reaction.

    Returns:
        A gap record built from the transition's origin and selectors.
    """
    name = tr_map.get("name")
    source = tr_map.get("from")
    target = tr_map.get("to")
    return ReactionGap(
        origin=str(tr_map.get(ORIGIN_KEY, "transitions")),
        name=name if isinstance(name, str) and name.strip() else None,
        source=source if isinstance(source, str) else None,
        target=target if isinstance(target, str) else None,
        reason=reason,
    )


def reaction_gap_for(reaction: ReactionArtifactIR, reason: str) -> ReactionGap:
    """Describe a reaction artifact that was built but could not be compiled.

    Returns:
        A gap record carrying the artifact's origin and selectors.
    """
    return ReactionGap(
        origin=reaction.origin or "transitions",
        name=reaction.name,
        source=reaction.from_selector,
        target=reaction.to_selector,
        reason=reason,
    )


def _in_order_wildcard_axes(tokens: list[Any]) -> list[str]:
    """Return wildcard axis names from parsed selector tokens, in order.

    Returns:
        Axis names for each :class:`WildcardToken` in ``tokens``, in the
        order they appear, without duplicates.
    """
    axes: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if isinstance(tok, WildcardToken) and tok.axis not in seen:
            axes.append(tok.axis)
            seen.add(tok.axis)
    return axes


class _ReactantMetadata(NamedTuple):
    """Reactant and dependency metadata for one reaction artifact."""

    reactants: tuple[ReactionReactantIR, ...]
    complete: bool
    dependencies: tuple[ReactionReactantIR, ...] = ()
    propensity_order: int | None = None
    dependencies_complete: bool = False


def _reactant_ir(ref: StateReference, order: int) -> ReactionReactantIR:
    """Convert an inferred state reference into reactant metadata.

    Returns:
        The reactant at ``order``.
    """
    return ReactionReactantIR(
        state_base=ref.base,
        state_axes=ref.axes,
        full_axes=ref.full_axes,
        pinned=ref.pinned,
        order=order,
    )


def _channel_reference(
    ref: StateReference,
    *,
    transition_name: str,
    channel_axes: tuple[str, ...],
) -> StateReference:
    """Check that an inferred reference varies only along channel axes.

    Returns:
        ``ref`` unchanged.

    Raises:
        InvalidRhsSpecError: If the reference has a free axis that is not a
            reaction channel axis.
    """
    extra = tuple(axis for axis in ref.axes if axis not in channel_axes)
    if extra:
        raise InvalidRhsSpecError(
            detail=(
                f"transition {transition_name!r} declares reactants: auto, "
                f"but its rate reads state {ref.base!r} along axes outside "
                f"the reaction channels: {extra!r}"
            )
        )
    return ref


def _auto_reactants_ir(  # ruff: ignore[too-many-arguments]
    rate: Expr,
    *,
    transition_name: str,
    source: StateReference | None,
    channel_axes: tuple[str, ...],
    state_axes: Mapping[str, tuple[str, ...]],
    axis_lookup: Mapping[str, list[str]],
) -> _ReactantMetadata:
    """Infer reactants, or dependencies, for ``reactants: auto``.

    A rate that is a single product of states yields complete reactants:
    the consumed source at order one plus each state factor at its power,
    so a rate that reads its own source raises the source's order. Any
    other rate yields the consumed source as its only reactant, marked
    incomplete, plus every state the propensity reads and a bound on its
    elasticity.

    Returns:
        The inferred metadata, with the source first.

    Raises:
        InvalidRhsSpecError: If the rate's state dependence has no
            structural description, or reads state off the channel axes.
    """
    sources = () if source is None else (source,)
    try:
        factors = infer_state_factors(
            rate, state_axes=state_axes, axis_lookup=axis_lookup
        )
    except NotInferableError:
        factors = None
    if factors is not None:
        orders: dict[StateReference, int] = dict.fromkeys(sources, 1)
        for ref, power in factors.items():
            key = _channel_reference(
                ref, transition_name=transition_name, channel_axes=channel_axes
            )
            orders[key] = orders.get(key, 0) + power
        return _ReactantMetadata(
            tuple(starmap(_reactant_ir, orders.items())), complete=True
        )

    try:
        order = elasticity_order(rate, state_axes=state_axes) + len(sources)
        read = state_dependencies(rate, state_axes=state_axes, axis_lookup=axis_lookup)
    except NotInferableError as error:
        raise InvalidRhsSpecError(
            detail=(
                f"transition {transition_name!r} declares reactants: auto, but "
                f"its rate {error}; declare them explicitly"
            )
        ) from error
    dependencies = dict.fromkeys(sources)
    dependencies.update(
        dict.fromkeys(
            _channel_reference(
                ref, transition_name=transition_name, channel_axes=channel_axes
            )
            for ref in read
        )
    )
    return _ReactantMetadata(
        reactants=tuple(_reactant_ir(ref, 1) for ref in sources),
        complete=False,
        dependencies=tuple(_reactant_ir(ref, 1) for ref in dependencies),
        propensity_order=max(order, 1),
        dependencies_complete=True,
    )


def _build_reactants_ir(  # ruff: ignore[too-many-arguments]
    tr_map: Mapping[str, Any],
    *,
    transition_name: str,
    rate: Expr,
    source_only: bool,
    from_base: str | None,
    from_axes: tuple[str, ...],
    full_axes: tuple[str, ...],
    from_pinned: tuple[tuple[str, str], ...],
    state_axes: Mapping[str, tuple[str, ...]],
    axis_lookup: Mapping[str, list[str]],
) -> _ReactantMetadata:
    """Build and validate molecular reactants for one reaction artifact.

    Args:
        tr_map: The transition mapping.
        transition_name: The transition's name, for error messages.
        rate: The alias-inlined rate IR.
        source_only: Whether the transition has no ``from`` state.
        from_base: The consumed state's base, or ``None`` when source-only.
        from_axes: The reaction's channel axes.
        full_axes: The consumed state's declared axes.
        from_pinned: Coordinates the ``from`` selector pins.
        state_axes: Each state base's declared axes.
        axis_lookup: Each axis's declared coordinates.

    Returns:
        The reaction's reactant metadata. An omitted declaration synthesizes
        the consumed source at order one. It is complete only when the rate
        provably reads no state, since catalysts cannot otherwise be ruled
        out. ``reactants: auto`` infers them, or the rate's dependencies,
        from the rate.
    """
    source = (
        None
        if source_only
        else StateReference(
            base=cast("str", from_base),
            axes=from_axes,
            full_axes=full_axes,
            pinned=from_pinned,
        )
    )
    raw = tr_map.get("reactants")
    if raw == REACTANTS_AUTO:
        return _auto_reactants_ir(
            rate,
            transition_name=transition_name,
            source=source,
            channel_axes=from_axes,
            state_axes=state_axes,
            axis_lookup=axis_lookup,
        )
    if raw is None:
        complete = bool(state_axes) and not may_read_state(rate, state_axes)
        return _ReactantMetadata(
            tuple(_reactant_ir(ref, 1) for ref in ((source,) if source else ())),
            complete,
        )
    return _ReactantMetadata(
        _explicit_reactants_ir(
            raw,
            transition_name=transition_name,
            source=source,
            channel_axes=from_axes,
            state_axes=state_axes,
            axis_lookup=axis_lookup,
        ),
        complete=True,
    )


def check_reactant_selector(
    selector: str,
    *,
    where: str,
    state_axes: Mapping[str, tuple[str, ...]],
    axis_lookup: Mapping[str, list[str]],
) -> tuple[str, list[PinnedToken | WildcardToken]]:
    """Check a reactant's state selector against the declared states and axes.

    Returns:
        The state's base and its selector tokens.

    Raises:
        InvalidRhsSpecError: If the selector names an axis, state or coordinate
            that is not declared, or does not select the state's axes in order.
    """
    base, tokens = parse_selector(selector)
    place = f"{where} reactant state {selector!r}"
    for token in tokens:
        if token.axis.partition(":")[0].strip() not in axis_lookup:
            raise InvalidRhsSpecError(
                detail=f"{place} references unknown axis {token.axis!r}"
            )
    expected_axes = state_axes.get(base)
    if expected_axes is None:
        raise InvalidRhsSpecError(detail=f"{place} has unknown state base {base!r}")
    if tuple(token.axis for token in tokens) != expected_axes:
        raise InvalidRhsSpecError(
            detail=f"{place} must select axes {expected_axes!r} in declaration order"
        )
    for token in tokens:
        if (
            isinstance(token, PinnedToken)
            and token.coord not in axis_lookup[token.axis]
        ):
            raise InvalidRhsSpecError(
                detail=f"{place} pins unknown coordinate {token.axis}={token.coord}"
            )
    return base, tokens


def _explicit_reactants_ir(  # ruff: ignore[too-many-arguments]
    raw: object,
    *,
    transition_name: str,
    source: StateReference | None,
    channel_axes: tuple[str, ...],
    state_axes: Mapping[str, tuple[str, ...]],
    axis_lookup: Mapping[str, list[str]],
) -> tuple[ReactionReactantIR, ...]:
    """Validate an explicit ``reactants:`` list against the reaction.

    Returns:
        The declared reactants, in declaration order.

    Raises:
        InvalidRhsSpecError: If the declaration cannot align with the
            reaction-channel axes or declared state layout, or omits the
            consumed source.
    """
    # Basic shape/type validation happens in _validate_transition_mapping.
    # Keep a defensive guard here because this internal builder also has a
    # narrow direct-call surface.
    if not isinstance(raw, list):
        raise InvalidRhsSpecError(
            detail=(
                f"transition {transition_name!r} reactants must be a list or "
                f"{REACTANTS_AUTO!r}"
            )
        )

    reactants: list[ReactionReactantIR] = []
    seen: set[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]]] = set()
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise InvalidRhsSpecError(
                detail=(
                    f"transition {transition_name!r} reactants[{idx}] must be a mapping"
                )
            )
        state_s = entry.get("state")
        order = entry.get("order")
        if not isinstance(state_s, str) or not state_s.strip():
            raise InvalidRhsSpecError(
                detail=(
                    f"transition {transition_name!r} reactants[{idx}].state "
                    "must be a non-empty string"
                )
            )
        if not isinstance(order, int) or isinstance(order, bool) or order < 1:
            raise InvalidRhsSpecError(
                detail=(
                    f"transition {transition_name!r} reactants[{idx}].order "
                    "must be a positive integer"
                )
            )

        base, tokens = check_reactant_selector(
            state_s,
            where=f"transition {transition_name!r}",
            state_axes=state_axes,
            axis_lookup=axis_lookup,
        )
        reactant_full_axes = tuple(tok.axis for tok in tokens)
        reactant_axes = tuple(
            tok.axis for tok in tokens if isinstance(tok, WildcardToken)
        )
        extra_axes = tuple(axis for axis in reactant_axes if axis not in channel_axes)
        if extra_axes:
            raise InvalidRhsSpecError(
                detail=(
                    f"transition {transition_name!r} reactant state {state_s!r} "
                    f"has wildcard axes outside reaction channels: {extra_axes!r}"
                )
            )
        reactant_pinned = tuple(
            (tok.axis, tok.coord) for tok in tokens if isinstance(tok, PinnedToken)
        )

        key = (base, reactant_axes, reactant_pinned)
        if key in seen:
            raise InvalidRhsSpecError(
                detail=(
                    f"transition {transition_name!r} repeats reactant state "
                    f"{state_s!r}; express multiplicity with one order"
                )
            )
        seen.add(key)
        reactants.append(
            ReactionReactantIR(
                state_base=base,
                state_axes=reactant_axes,
                full_axes=reactant_full_axes,
                pinned=reactant_pinned,
                order=order,
            )
        )

    if source is not None and (source.base, source.axes, source.pinned) not in seen:
        raise InvalidRhsSpecError(
            detail=(
                f"transition {transition_name!r} explicit reactants must "
                "include its consumed from-state selector"
            )
        )

    return tuple(reactants)


@dataclass(frozen=True, slots=True)
class _AliasTemplate:
    """One alias declaration in template-symbolic (axes-still-free) form.

    Attributes:
        axes: The axes the alias's own selector declares, in selector
            order -- ``("age", "loc")`` for ``foi[age, loc]``. Order
            matters: a reference is matched to these positionally, so
            ``foi[age, loc:d1]`` binds ``loc`` and leaves ``age`` free.
        body: The alias's Reduce-preserving, axes-still-symbolic IR.
    """

    axes: tuple[str, ...]
    body: Expr


def _parse_alias_templates(
    aliases_raw: Mapping[str, Any],
    *,
    shaped_params: Mapping[str, tuple[str, ...]],
    axis_lookup: dict[str, list[str]],
    state_axes: Mapping[str, tuple[str, ...]],
) -> dict[str, _AliasTemplate]:
    """Parse each alias declaration into template-symbolic form.

    op_system's alias-inlining machinery (``inline_aliases`` /
    ``_build_aliases_ir_from_raw``) only ever operates on fully
    per-cell-expanded alias names -- there is no template-symbolic form of
    a templated alias body anywhere else in the package. This builds one
    locally, so a rate expression referencing an alias can be inlined at
    template scope, matching how this module already treats rate
    expressions in general.

    Bodies are NOT yet resolved against one another; see
    :func:`_resolve_alias_templates`.

    Returns:
        Mapping from alias base name to its :class:`_AliasTemplate`.
        Aliases with a non-string body or a non-wildcard LHS token (a
        pinned-axis alias declaration, e.g. ``foi[age, loc=d1]:``) are
        omitted -- out of scope here, not an error.
    """
    out: dict[str, _AliasTemplate] = {}
    for raw_key, expr_val in aliases_raw.items():
        if not isinstance(expr_val, str) or not expr_val.strip():
            continue
        base, tokens = parse_selector(_normalize_bracket_key(raw_key))
        token_list = list(tokens)
        if any(not isinstance(tok, WildcardToken) for tok in token_list):
            continue
        body = expand_inline_templates(
            bind_reduced_axes(
                parse_expr_to_ir(expr_val, lower_helpers=True),
                result_axes=_in_order_wildcard_axes(token_list),
                layouts=state_axes,
                axis_coords=axis_lookup,
            ),
            assignment={},
            shaped_params=shaped_params,
            axis_lookup=axis_lookup,
        )
        out[base] = _AliasTemplate(
            axes=tuple(_in_order_wildcard_axes(token_list)), body=body
        )
    return out


def _alias_index_substitution(
    declared_axes: tuple[str, ...],
    ref_indices: tuple[AxisIndex, ...],
    *,
    axis_names: frozenset[str],
) -> dict[str, AxisIndex] | None:
    """Map an alias's declared axes onto the indices a reference supplies.

    Three reference shapes occur in practice, distinguished exactly as
    :func:`op_system._ir.classify_axis_index` does:

    * FREE on its own axis (``gravity_pressure[loc]``) -- the body is used
      as written, no rewrite.
    * COORD (``infectious_weighted[loc:lp]``) -- the declared axis is
      bound to ``lp``. Covers both a reduction binding variable and a
      literal coordinate pin (``foi[age, loc:d1]``); they share this IR
      shape and want the same rewrite.
    * COORD_SYMBOL (``trv[v]`` inside ``apply_along(..., vax=v)``) -- the
      reference labels the position with the reduction's binding variable
      instead of the axis name, so the declared axis is bound to that
      variable.

    Returns:
        Mapping from declared axis name to the :class:`AxisIndex` every
        FREE occurrence of that axis in the body must become, or ``None``
        when the reference is out of scope (wrong arity, or renaming one
        registered axis to another -- the body's own buffer references
        need not carry the new axis at all, so that is not substitution
        this pass can safely perform).
    """
    if len(ref_indices) != len(declared_axes):
        return None
    subst: dict[str, AxisIndex] = {}
    for axis, idx in zip(declared_axes, ref_indices, strict=True):
        if idx.coord is not None:
            subst[axis] = AxisIndex(axis=axis, coord=idx.coord)
        elif idx.axis == axis:
            continue
        elif idx.axis in axis_names:
            return None
        else:
            subst[axis] = AxisIndex(axis=axis, coord=idx.axis)
    return subst


def _apply_axis_substitution(expr: Expr, subst: Mapping[str, AxisIndex]) -> Expr:
    """Bind an alias body's FREE axis indices per ``subst``.

    In ``apply_along(X[loc], loc=lp)`` the bare ``X[loc]`` still denotes the
    outer free axis (the bound form is ``X[loc:lp]``), which is precisely
    the co-occurrence ``_ir_lower._binding_needs_own_label``
    exists to detect. Only a sum that uses the name of the axis as its
    variable, ``loc=loc``, binds the bare index itself.

    Returns:
        A new IR expression with the substitution applied; ``expr``
        itself when nothing matches.
    """
    if isinstance(expr, Subscript):
        new_indices: list[AxisIndex] = []
        changed = False
        for idx in expr.indices:
            repl = subst.get(idx.axis) if idx.coord is None else None
            if repl is None:
                new_indices.append(idx)
                continue
            new_indices.append(repl)
            changed = True
        if changed:
            return Subscript(name=expr.name, indices=tuple(new_indices))
        return expr
    if isinstance(expr, Reduce):
        own = {var for _, var in expr.bindings}
        subst = {axis: idx for axis, idx in subst.items() if axis not in own}
    return _map_children(expr, lambda e: _apply_axis_substitution(e, subst))


def _rename_bound_vars(expr: Expr, renames: Mapping[str, str]) -> Expr:
    """Alpha-rename reduction binding variables, respecting their scopes.

    Only names actually bound by a ``Reduce`` inside ``expr`` are
    renamed, and only within that ``Reduce``'s own body -- a name that is
    merely referenced (bound by an enclosing scope outside ``expr``) is
    left alone.

    Returns:
        A new IR expression with the renames applied; ``expr`` itself
        when no enclosing binding matches.
    """
    if isinstance(expr, Reduce):
        active = {var: renames[var] for _, var in expr.bindings if var in renames}
        if not active:
            return _map_children(expr, lambda e: _rename_bound_vars(e, renames))
        bindings = tuple((axis, active.get(var, var)) for axis, var in expr.bindings)
        return Reduce(
            kind=expr.kind,
            bindings=bindings,
            body=_rename_bound_vars(_rename_var_references(expr.body, active), renames),
            filters=expr.filters,
            kernel=expr.kernel,
        )
    return _map_children(expr, lambda e: _rename_bound_vars(e, renames))


def _rename_var_references(expr: Expr, renames: Mapping[str, str]) -> Expr:
    """Rewrite subscript positions that name a renamed binding variable.

    A binding variable reaches a ``Subscript`` in two forms: as the coord
    of a bound position (``I[vax:v]``) and as a bare axis label where the
    spec uses the variable itself (``I[ap]``) -- both are rewritten, the
    same pair ``_ir_lower._lower_reduce`` accounts for.

    Returns:
        A new IR expression with matching positions renamed; ``expr``
        itself when nothing matches.
    """
    if isinstance(expr, Subscript):
        new_indices: list[AxisIndex] = []
        changed = False
        for idx in expr.indices:
            if idx.coord is not None and idx.coord in renames:
                new_indices.append(AxisIndex(axis=idx.axis, coord=renames[idx.coord]))
                changed = True
            elif idx.coord is None and idx.axis in renames:
                new_indices.append(AxisIndex(axis=renames[idx.axis]))
                changed = True
            else:
                new_indices.append(idx)
        if changed:
            return Subscript(name=expr.name, indices=tuple(new_indices))
        return expr
    return _map_children(expr, lambda e: _rename_var_references(e, renames))


def _bound_vars(expr: Expr) -> frozenset[str]:
    """Return every reduction binding variable bound anywhere under ``expr``.

    Returns:
        The set of binding variable names.
    """
    return frozenset(
        var
        for node in walk(expr)
        if isinstance(node, Reduce)
        for _, var in node.bindings
    )


def _inline_alias_body(
    template: _AliasTemplate,
    ref: Subscript,
    *,
    axis_names: frozenset[str],
) -> Expr | None:
    """Instantiate one alias reference against the alias's resolved body.

    Returns:
        The alias body rewritten for this reference site, or ``None``
        when the reference shape is out of scope.
    """
    subst = _alias_index_substitution(template.axes, ref.indices, axis_names=axis_names)
    if subst is None:
        return None
    body = template.body
    # Capture avoidance: the coord symbols we are about to substitute in
    # (e.g. the ``lp`` of ``infectious_weighted[loc:lp]``) belong to a
    # reduction enclosing the REFERENCE. If the body happens to bind the
    # same name itself, the substituted ``loc:lp`` would be captured by
    # that inner binding instead. Rename the body's colliding bindings.
    incoming = {idx.coord for idx in subst.values() if idx.coord is not None}
    clashing = incoming & _bound_vars(body)
    if clashing:
        body = _rename_bound_vars(
            body, {var: f"{var}__op_alias{n}" for n, var in enumerate(sorted(clashing))}
        )
    return _apply_axis_substitution(body, subst)


def _substitute_alias_refs(
    expr: Expr,
    templates: Mapping[str, _AliasTemplate],
    *,
    axis_names: frozenset[str],
) -> Expr:
    """Replace in-scope alias references with their bodies.

    A bracketed reference (``foi[age]``) is a ``Subscript``. An axis-less
    alias is referenced by bare name, a ``Sym``, and has nothing to bind. A bare
    reference to a templated alias stays out of scope.

    ``templates`` bodies are expected to be already resolved (free of
    alias references themselves), so this performs a single pass.

    Returns:
        A new IR expression with in-scope alias references inlined;
        structurally equal to ``expr`` when no replacements occur.
    """
    if isinstance(expr, Sym):
        template = templates.get(expr.name)
        return expr if template is None or template.axes else template.body
    if isinstance(expr, Subscript):
        template = templates.get(expr.name)
        if template is None:
            return expr
        inlined = _inline_alias_body(template, expr, axis_names=axis_names)
        return expr if inlined is None else inlined
    return _map_children(
        expr, lambda e: _substitute_alias_refs(e, templates, axis_names=axis_names)
    )


def _alias_references(expr: Expr, alias_names: Collection[str]) -> set[str]:
    """Return the aliases ``expr`` references, bracketed or by bare name.

    Returns:
        The subset of ``alias_names`` occurring as a ``Subscript`` or as a
        free ``Sym`` under ``expr``.
    """
    names = set(free_symbols(expr)) | {sub.name for sub in iter_subscripts(expr)}
    return names.intersection(alias_names)


def _inline_rate_aliases(
    rate: Expr,
    templates: Mapping[str, _AliasTemplate],
    *,
    alias_names: Collection[str],
    axis_names: frozenset[str],
) -> Expr | None:
    """Inline a rate's alias references, or detect that some remain.

    An alias left in the rate (one on a reference cycle, a templated alias
    referenced by bare name, or an out-of-scope declaration) has no value
    when the propensity is evaluated.

    Returns:
        The rate with every alias inlined, or ``None`` when an alias
        reference remains.
    """
    if templates:
        rate = _substitute_alias_refs(rate, templates, axis_names=axis_names)
    return None if _alias_references(rate, alias_names) else rate


def _resolve_alias_templates(
    parsed: Mapping[str, _AliasTemplate],
    *,
    axis_names: frozenset[str],
) -> dict[str, _AliasTemplate]:
    """Inline alias-to-alias references so every body stands alone.

    Resolves the whole chain, not just one level: an alias
    whose body references an alias that itself references a third is
    fully expanded. Bodies are resolved depth-first and memoized, so each
    is expanded once regardless of how many aliases reference it.

    Cycle detection mirrors ``_ir_templates._detect_alias_cycle`` but
    operates at template-symbolic scope, where a reference is a
    ``Subscript`` with symbolic axes rather than the fully-expanded
    per-cell ``Sym`` that function expects. An alias on a cycle -- and
    any alias that transitively references one -- is dropped from the
    result, so a rate referencing it is left unresolved and reported as an
    ``unresolved_alias`` gap, not an error.

    Returns:
        Mapping from alias base name to a template whose body contains no
        remaining alias references.
    """
    resolved: dict[str, _AliasTemplate] = {}
    visiting: set[str] = set()
    failed: set[str] = set()

    def _resolve(name: str) -> _AliasTemplate | None:
        if name in resolved:
            return resolved[name]
        if name in failed or name in visiting:
            failed.add(name)  # cycle, or already known unresolvable
            return None
        template = parsed.get(name)
        if template is None:
            return None
        visiting.add(name)
        try:
            deps = _alias_references(template.body, parsed) - {name}
            usable: dict[str, _AliasTemplate] = {}
            for dep in deps:
                dep_template = _resolve(dep)
                if dep_template is None:
                    failed.add(name)
                    return None
                usable[dep] = dep_template
            body = (
                _substitute_alias_refs(template.body, usable, axis_names=axis_names)
                if usable
                else template.body
            )
        finally:
            visiting.discard(name)
        out = _AliasTemplate(axes=template.axes, body=body)
        resolved[name] = out
        return out

    for name in parsed:
        _resolve(name)
    return resolved


def _build_alias_bodies(
    aliases_raw: Mapping[str, Any],
    *,
    shaped_params: Mapping[str, tuple[str, ...]],
    axis_lookup: dict[str, list[str]],
    state_axes: Mapping[str, tuple[str, ...]],
) -> dict[str, _AliasTemplate]:
    """Build fully-resolved template-symbolic bodies for every alias.

    Returns:
        Mapping from alias base name to a template whose body contains no
        remaining alias references.
    """
    parsed = _parse_alias_templates(
        aliases_raw,
        shaped_params=shaped_params,
        axis_lookup=axis_lookup,
        state_axes=state_axes,
    )
    return _resolve_alias_templates(parsed, axis_names=frozenset(axis_lookup))


@dataclass(frozen=True, slots=True)
class _Route:
    """The ``axis:alias`` structure of a routing or fan-out transition."""

    axis: str
    source_alias: str | None
    target_alias: str


def _alias_token(token: Any) -> tuple[str, str] | None:  # ruff: ignore[any-type]
    """Return ``(axis, alias)`` for an ``axis:alias`` wildcard token."""
    if isinstance(token, WildcardToken) and ":" in token.axis:
        axis, alias = (part.strip() for part in token.axis.split(":", 1))
        return axis, alias
    return None


def _find_route(frm_tokens: list[Any], to_tokens: list[Any]) -> _Route | None:
    """Describe a transition's routed axis, if it has one.

    Returns:
        The routed axis and aliases, or ``None`` for an ordinary transition.
        Deterministic normalization has already validated the structure.
    """
    targets = [a for a in (_alias_token(t) for t in to_tokens) if a]
    if len(targets) != 1:
        return None
    axis, target_alias = targets[0]
    sources = [a for a in (_alias_token(t) for t in frm_tokens) if a]
    return _Route(
        axis=axis,
        source_alias=sources[0][1] if sources else None,
        target_alias=target_alias,
    )


def _unalias_tokens(tokens: list[Any]) -> list[Any]:
    """Replace ``axis:alias`` wildcard tokens with the bare axis.

    Returns:
        Tokens naming real axes only.
    """
    out: list[Any] = []
    for token in tokens:
        aliased = _alias_token(token)
        out.append(WildcardToken(axis=aliased[0]) if aliased else token)
    return out


def routed_axis_label(axis: str, from_axes: tuple[str, ...]) -> str:
    """Return the propensity label for a routed target axis.

    A routing transition's source also varies over the routed axis, so the
    target coordinate is labelled ``{axis}#to`` to keep the two dimensions
    apart during lowering. A fan-out source lacks the axis, so it keeps its
    own name.

    Returns:
        The synthetic or real axis label.
    """
    return f"{axis}#to" if axis in from_axes else axis


def routing_offdiag_axis(tr_map: Mapping[str, Any]) -> str | None:
    """Return the routed axis whose diagonal is a no-op, if any.

    When a routing transition's source and target are the same slice apart
    from the routed axis, ``i == j`` moves nothing; deterministically the
    diagonal inflow and outflow cancel, whatever ``R[i, i]`` is (a waning
    generator's negative diagonal included). Its propensity must therefore
    be masked to zero.

    Returns:
        The routed axis, or ``None`` when the diagonal moves mass or the
        transition does not route a source axis.
    """
    frm, to = tr_map.get("from"), tr_map.get("to")
    if not isinstance(frm, str) or not isinstance(to, str):
        return None
    frm_base, frm_tokens = parse_selector(frm)
    to_base, to_tokens = parse_selector(to)
    route = _find_route(list(frm_tokens), list(to_tokens))
    if route is None or route.source_alias is None or frm_base != to_base:
        return None
    if _unalias_tokens(list(frm_tokens)) != _unalias_tokens(list(to_tokens)):
        return None
    return route.axis


def offdiag_constant_name(axis: str) -> str:
    """Return the synthesized ``[axis, axis]`` off-diagonal mask's name.

    Returns:
        Shaped-parameter name for a matrix that is 0 on the diagonal and 1
        elsewhere.
    """
    return f"__op_system_offdiag__{axis}"


def _bind_route_aliases(expr: Expr, route: _Route, label: str) -> Expr:
    """Turn the rate's routing aliases into free propensity axes.

    ``axis:source_alias`` becomes the free source axis and
    ``axis:target_alias`` the free ``label`` axis.

    Returns:
        The rewritten IR.
    """
    if isinstance(expr, Subscript):
        indices: list[AxisIndex] = []
        for idx in expr.indices:
            if idx.axis == route.axis and idx.coord == route.source_alias:
                indices.append(AxisIndex(axis=route.axis))
            elif idx.axis == route.axis and idx.coord == route.target_alias:
                indices.append(AxisIndex(axis=label, kind=AxisKind.FREE))
            else:
                indices.append(idx)
        return Subscript(name=expr.name, indices=tuple(indices))
    return _map_children(expr, lambda e: _bind_route_aliases(e, route, label))


def _split_shift_offsets(
    shift: object, to_wc_axes: list[str]
) -> tuple[list[str], tuple[tuple[str, int], ...]]:
    """Move an axis-wide shift's axis from the copied axes to ``offsets``.

    The shifted axis varies per firing but is not copied to the
    destination: it is offset by ``step`` instead.

    Returns:
        ``(to_axes, offsets)``; unchanged axes and ``()`` for other
        transitions.
    """
    if not isinstance(shift, _AxisShift):
        return to_wc_axes, ()
    return (
        [ax for ax in to_wc_axes if ax != shift.axis],
        ((shift.axis, shift.step),),
    )


def _mask_stay_sources(shift: object, propensity: Expr) -> Expr:
    """Zero a ``boundary: stay`` shift's propensity where the target is off-axis.

    Returns:
        ``propensity`` times the synthesized keep mask, or ``propensity``
        itself for every other transition.
    """
    if not isinstance(shift, _AxisShift) or shift.boundary != "stay":
        return propensity
    keep = Subscript(
        name=coord_shift_constant_names(shift.axis, shift.tag())[1],
        indices=(AxisIndex(axis=shift.axis),),
    )
    return Apply(op="*", args=(propensity, keep))


def _mask_routing_diagonal(
    tr_map: Mapping[str, Any], route_label: str | None, propensity: Expr
) -> Expr:
    """Zero a same-slice routing propensity on its no-op diagonal.

    Returns:
        ``propensity`` times the synthesized off-diagonal mask, or
        ``propensity`` itself when the diagonal moves mass or the
        transition does not route a source axis.
    """
    offdiag_axis = routing_offdiag_axis(tr_map)
    if offdiag_axis is None or route_label is None:
        return propensity
    offdiag = Subscript(
        name=offdiag_constant_name(offdiag_axis),
        indices=(
            AxisIndex(axis=offdiag_axis),
            AxisIndex(axis=route_label, kind=AxisKind.FREE),
        ),
    )
    return Apply(op="*", args=(propensity, offdiag))


def build_reaction_artifacts_ir(  # ruff: ignore[too-many-arguments, too-many-locals, too-many-statements]
    transitions_raw: list[Mapping[str, Any]],
    *,
    axes: list[dict[str, Any]],
    axis_lookup: dict[str, list[str]],
    shaped_params: Mapping[str, tuple[str, ...]] | None = None,
    time_axis_name: str | None = None,
    aliases_raw: Mapping[str, Any] | None = None,
    state_axes: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[tuple[ReactionArtifactIR, ...], tuple[ReactionGap, ...]]:
    """Build per-transition reaction artifacts for in-scope named transitions.

    Runs independently of (and has no effect on) the deterministic
    per-state equation construction in ``_build_transition_equations_ir``.

    Args:
        transitions_raw: The spec's raw (pre-expansion) ``transitions:``
            entries.
        axes: The spec's raw (pre-expansion) ``axes:`` entries.
        axis_lookup: Mapping from axis name to its declared coord list.
        shaped_params: Optional mapping from shaped-parameter base name to
            its registered axis tuple (see ``expand_inline_templates``).
        time_axis_name: Optional name of the spec's time axis, if any --
            excluded from the from-side wildcard-axis scope check since
            the engine handles it separately.
        aliases_raw: Optional raw ``aliases:`` mapping from the spec (LHS
            selector string, e.g. ``"foi[age, loc]"``, to RHS expression
            string). A rate referencing an alias has that alias's
            template-symbolic body inlined before the axis-scope check
            below, following the whole chain when that alias references
            further aliases -- see :func:`_build_alias_bodies`. Axis-less
            aliases are referenced by bare name. A rate still referencing
            an alias afterwards (one on a reference cycle, or one whose
            reference shape is out of scope) gets an ``unresolved_alias``
            gap.
        state_axes: Mapping from state base to its full declared axis tuple,
            used to validate explicit reactant selectors.

    Returns:
        ``(artifacts, gaps)``. ``artifacts`` has one
        :class:`ReactionArtifactIR` per named, in-scope transition, in
        declaration order. Transitions without a ``name:``, transitions
        whose ``to``-side introduces a
        wildcard axis absent from ``from`` (not applicable to a source-only
        transition, which has no ``from``-side to compare against), and
        transitions whose rate (after alias inlining) references a free axis
        outside the from-side wildcard set (the to-side wildcard set, for a
        source-only transition) are omitted from ``artifacts`` (not an
        error -- see module docstring). Each omission is recorded in
        ``gaps`` as a :class:`ReactionGap` with its reason.
    """
    shaped = shaped_params or {}
    declared_state_axes = state_axes or {}
    alias_bodies = _build_alias_bodies(
        aliases_raw or {},
        shaped_params=shaped,
        axis_lookup=axis_lookup,
        state_axes=declared_state_axes,
    )
    alias_names = frozenset(
        parse_selector(_normalize_bracket_key(raw_key))[0]
        for raw_key in aliases_raw or {}
    )
    axis_names = frozenset(axis_lookup)
    out: list[ReactionArtifactIR] = []
    gaps: list[ReactionGap] = []

    for tr_map in transitions_raw:
        if not isinstance(tr_map, dict):
            continue
        shift = tr_map.get(COORD_SHIFT_KEY)
        name_s = tr_map.get("name")
        if not isinstance(name_s, str) or not name_s.strip():
            gaps.append(_transition_gap(tr_map, "unnamed"))
            continue

        frm_raw = tr_map.get("from")
        source_only = frm_raw is None

        to_s = _get_required_str(tr_map, idx=-1, key="to")
        rate_s = _get_required_str(tr_map, idx=-1, key="rate")
        to_base, to_tokens = parse_selector(to_s)
        route = (
            None
            if frm_raw is None
            else _find_route(list(parse_selector(str(frm_raw))[1]), list(to_tokens))
        )
        routed_axes = () if route is None else (route.axis,)
        to_tokens = _unalias_tokens(list(to_tokens))
        to_wc_axes, offsets = _split_shift_offsets(
            shift,
            [
                ax
                for ax in _in_order_wildcard_axes(list(to_tokens))
                if ax not in routed_axes
            ],
        )

        if source_only:
            # No from-side template at all -- the propensity's shape is
            # the destination's own wildcard axes (one independent hazard
            # per destination cell), and there's nothing to check the
            # to-side against.
            frm_base = None
            frm_tokens: list[Any] = []
            frm_wc_axes = to_wc_axes
            frm_wc_set = set(to_wc_axes)
        else:
            frm_s = _get_required_str(tr_map, idx=-1, key="from")
            frm_base, raw_frm_tokens = parse_selector(frm_s)
            frm_tokens = _unalias_tokens(list(raw_frm_tokens))
            frm_wc_axes = _in_order_wildcard_axes(list(frm_tokens))
            frm_wc_set = set(frm_wc_axes)

            # to-side must not introduce a wildcard axis absent from from-side.
            if any(ax not in frm_wc_set for ax in to_wc_axes):
                gaps.append(_transition_gap(tr_map, "target_axis_not_on_source"))
                continue

        ir_rate_raw = _inline_rate_aliases(
            bind_reduced_axes(
                parse_expr_to_ir(rate_s, lower_helpers=True),
                result_axes=transition_axes(frm_tokens, to_tokens, name_s),
                cell_axes=axis_lookup,
                layouts=declared_state_axes,
                axis_coords=axis_lookup,
            ),
            alias_bodies,
            alias_names=alias_names,
            axis_names=axis_names,
        )
        if ir_rate_raw is None:
            gaps.append(_transition_gap(tr_map, "unresolved_alias"))
            continue
        route_label = None
        if route is not None:
            # Each (source cell, target coordinate) pair is its own channel.
            route_label = routed_axis_label(route.axis, tuple(frm_wc_axes))
            ir_rate_raw = _bind_route_aliases(ir_rate_raw, route, route_label)
        # Rate must not reference an axis outside the from-side wildcard
        # set (other than the time axis, which is handled separately by
        # the engine, not baked into the propensity template).
        # Only FREE indices determine the firing-cell shape. Coordinates
        # pinned literally or bound inside a Reduce do not create channels.
        # Inspect after alias inlining so a reduction in an alias has the
        # same scope as one written directly in the rate.
        rate_axes = _free_axes_in(ir_rate_raw, shaped={}, memo={})
        if any(
            ax not in frm_wc_set
            and ax not in {time_axis_name, route_label}
            and ax in axis_lookup
            for ax in rate_axes
        ):
            gaps.append(_transition_gap(tr_map, "rate_axis_out_of_scope"))
            continue

        rate_ir_reduce = expand_inline_templates(
            ir_rate_raw,
            assignment={},
            shaped_params=shaped,
            axis_lookup=axis_lookup,
        )
        rate_ir_full = expand_reduce_pointwise(
            rate_ir_reduce,
            axes=list(axes),
            shaped_params=shaped,
            open_axes=axis_names,
            axis_coords=axis_lookup,
        )

        if source_only:
            # No from_state to multiply by -- the propensity IS the rate
            # itself (one independent Poisson hazard per destination
            # cell). full_axes is the to-side template's own full axis
            # order (there is no from-side template at all).
            full_axes = tuple(tok.axis for tok in to_tokens)
            propensity_ir_full = rate_ir_full
            propensity_ir_reduce = rate_ir_reduce
            from_pinned: tuple[tuple[str, str], ...] = ()
        else:
            # Propensity = rate * from_state (the actual per-cell hazard),
            # NOT the bare rate -- mirrors the deterministic path's
            # tpl_flow_full construction in
            # _normalize._build_transition_equations_ir.
            #
            # from_sub must reference from_base's TRUE full shape, not just
            # its wildcard axes: a from-side PinnedToken (e.g.
            # `S[age, vax=u, loc]`) still needs that coordinate baked into
            # the Subscript, or the reference silently points at the wrong
            # (or a shape-mismatched) slice. full_axes -- every token's
            # axis, wildcard or pinned, in the selector's own declared
            # order -- is exactly from_base's true axis order (a
            # well-formed selector mentions every axis of the state it
            # references), so build indices from ALL of frm_tokens, not
            # just the wildcard subset.
            full_axes = tuple(tok.axis for tok in frm_tokens)
            assert frm_base is not None  # ruff: ignore[assert]  # narrows for mypy: not source_only here
            from_sub = Subscript(
                name=frm_base,
                indices=tuple(
                    AxisIndex(
                        axis=tok.axis,
                        coord=(tok.coord if isinstance(tok, PinnedToken) else None),
                    )
                    for tok in frm_tokens
                ),
            )
            propensity_ir_full = _mask_stay_sources(
                shift, Apply(op="*", args=(rate_ir_full, from_sub))
            )
            propensity_ir_reduce = _mask_stay_sources(
                shift, Apply(op="*", args=(rate_ir_reduce, from_sub))
            )
            propensity_ir_full = _mask_routing_diagonal(
                tr_map, route_label, propensity_ir_full
            )
            propensity_ir_reduce = _mask_routing_diagonal(
                tr_map, route_label, propensity_ir_reduce
            )

            # Every from-side pinned axis (full_axes minus from_axes) needs
            # its own coordinate recorded separately from `pinned` -- for a
            # point-to-point transition the same axis is pinned on both
            # sides but to DIFFERENT coordinates (e.g. vax=unvaccinated
            # here vs. vax=partial in `pinned`), so this can't be derived
            # from `pinned`.
            from_pinned = tuple(
                (tok.axis, tok.coord)
                for tok in frm_tokens
                if isinstance(tok, PinnedToken)
            )

        # Every to-side pinned axis needs a fixed scatter-target coordinate,
        # not just ones that are wildcard on from (the "collapse" case) --
        # an axis pinned on BOTH sides (e.g. vax=unvaccinated -> vax=partial
        # dose progression) is a "point-to-point" shift on that axis, not a
        # collapse, but the target coordinate still needs recording.
        pinned = tuple(
            (tok.axis, tok.coord) for tok in to_tokens if isinstance(tok, PinnedToken)
        )
        metadata = _build_reactants_ir(
            tr_map,
            transition_name=name_s,
            rate=rate_ir_reduce,
            source_only=source_only,
            from_base=frm_base,
            from_axes=tuple(frm_wc_axes),
            full_axes=full_axes,
            from_pinned=from_pinned,
            state_axes=declared_state_axes,
            axis_lookup=axis_lookup,
        )

        out.append(
            ReactionArtifactIR(
                name=name_s,
                from_base=frm_base,
                from_axes=tuple(frm_wc_axes),
                full_axes=full_axes,
                to_base=to_base,
                to_axes=tuple(to_wc_axes),
                pinned=pinned,
                from_pinned=from_pinned,
                rate_ir_full=rate_ir_full,
                rate_string=unparse_ir(rate_ir_full),
                propensity_ir_full=propensity_ir_full,
                propensity_ir_reduce=propensity_ir_reduce,
                reactants=metadata.reactants,
                reactants_complete=metadata.complete,
                dependencies=metadata.dependencies,
                propensity_order=metadata.propensity_order,
                dependencies_complete=metadata.dependencies_complete,
                offsets=offsets,
                origin=str(tr_map.get(ORIGIN_KEY, "transitions")),
                from_selector=None if source_only else str(frm_raw),
                to_selector=to_s,
                to_full_axes=tuple(tok.axis for tok in to_tokens),
                routed_axes=routed_axes,
            )
        )

    return tuple(out), tuple(gaps)


__all__ = [
    "ReactionArtifactIR",
    "ReactionGap",
    "ReactionReactantIR",
    "build_reaction_artifacts_ir",
    "reaction_gap_for",
]
