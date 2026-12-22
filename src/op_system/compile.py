"""op_system.compile.

Compile normalized RHS specifications into efficient, runnable callables.

This module is domain-agnostic and intentionally does not import flepimop2.

Contract
--------
- Accepts `NormalizedRhs` (from `op_system.specs`) and produces a `CompiledRhs`
  object containing an `eval_fn` suitable for numerical backends.
- Raises built-in exceptions with standardized messages.

Security note
-------------
Expressions are parsed and validated with a conservative AST whitelist.
RHS and latent-observable expressions use cached functions with explicit runtime
bindings. Their constructor evaluates a generated lambda once; separate reaction
callbacks retain their existing restricted code-object evaluation.
"""

from __future__ import annotations

import ast
import importlib
import warnings
from collections.abc import Mapping as _MappingABC
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    NoReturn,
    Protocol,
    SupportsFloat,
    SupportsIndex,
    cast,
)

import numpy as np
from array_api_compat import device as _device
from numpy.typing import NDArray

from op_system._array import array_namespace
from op_system._block_axes import (
    BlockAxisInfo,
    _check_expr_separable,
    analyze_block_axes,
)
from op_system._errors import InvalidExpressionError, UnsupportedFeatureError
from op_system._gauge_analysis import _analyze_gauges
from op_system._gauge_fix import _fix_gauge
from op_system._impulses import CompiledImpulse, _compile_impulses
from op_system._ir import (
    Expr,
    HistoryOp,
    extract_common_subexpressions,
    ir_to_ast_expr,
    unparse_ir,
    walk,
)
from op_system._normalize import ExprRhs, TransitionsRhs
from op_system._observables import (
    CompiledObservable,
    _compile_observables,
)
from op_system._operators import OperatorDescriptor
from op_system._reactions import ReactionGap, reaction_gap_for, routed_axis_label
from op_system._scientific_meta import _axis_declarations
from op_system._state_helpers import _bind_quadrature_weights, _bind_sum_state
from op_system._symbols import parse_expression_string

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from types import CodeType

    from op_system._parameter_meta import ParameterDeclaration
    from op_system._reactions import ReactionArtifactIR, ReactionReactantIR
    from op_system._scientific_meta import AxisDeclaration, StateDeclaration
    from op_system._typing import HistoryProvider
    from op_system.coordinates import StateCoordinateView
    from op_system.gauges import GaugeFixMap, GaugeInfo

    from .specs import NormalizedRhs

Float64Array = NDArray[np.float64]
StateDict = dict[str, Float64Array]
ScalarLike = SupportsFloat | SupportsIndex | str | bytes | None
_SAFE_BUILTINS = {"__import__": __import__}

_NUMERIC_DTYPE_KINDS = frozenset({"b", "i", "u", "f", "c"})


# Numerical values enter through object because optional native arrays and
# tracers do not share one static Array protocol. Namespace/dtype/shape guards
# validate them without coercion; narrow only the operation needed after that
# boundary. Expression environments also contain scalars, callbacks and options.
class _Indexable(Protocol):
    def __getitem__(self, idx: int | slice) -> object: ...


class _HistoryLifter(Protocol):
    def __call__(
        self,
        expr: Expr,
        *,
        cell_to_template: Mapping[str, tuple[str, tuple[str, ...]]],
    ) -> Expr: ...


@dataclass(frozen=True, slots=True)
class _HistoryCollectContext:
    """Context needed while collecting de-duplicated history requirements."""

    seen_by_key: dict[tuple[str, str, tuple[tuple[str, str], ...]], int]
    cell_to_template: Mapping[str, tuple[str, tuple[str, ...]]] | None
    lift_cell_ir_to_template: _HistoryLifter | None


def _check_numeric_dtype(xp: Any, dtype: object) -> None:  # ruff: ignore[any-type]
    """Validate that ``dtype`` is numeric in the Array-API sense.

    Mirrors :meth:`flepimop2.parameter.abc.ParameterValue.__post_init__`:
    use ``xp.isdtype(dtype, "numeric")`` and fall back to ``dtype.kind``
    for namespaces that predate ``isdtype``. Does *not* coerce.

    Raises:
        TypeError: If ``dtype`` is not a numeric Array-API dtype.
    """
    isdtype = getattr(xp, "isdtype", None)
    if isdtype is not None:
        try:
            if isdtype(dtype, "numeric"):
                return
        except (TypeError, ValueError):
            pass
    kind = getattr(dtype, "kind", None)
    if kind in _NUMERIC_DTYPE_KINDS:
        return
    msg = f"op_system requires numeric array dtype, got {dtype!r}"
    raise TypeError(msg)


# -----------------------------------------------------------------------------
# Error message constants
# -----------------------------------------------------------------------------

INVALID_EXPRESSION_PREFIX = "Invalid op_system expression."
COMPILATION_FAILED_PREFIX = "op_system compilation failed."
INVALID_STATE_SHAPE_PREFIX = "state has an invalid shape/value."
INVALID_PARAMETERS_PREFIX = "Invalid parameters for op_system."
UNSUPPORTED_FEATURE_PREFIX = "Unsupported op_system feature."

DISALLOWED_ATTRIBUTE_ACCESS = "disallowed attribute access"
ONLY_ATTRIBUTE_CALLS_ALLOWED = "only attribute calls allowed"
DISALLOWED_FUNCTION_CALL = "disallowed function call"


def _raise_invalid_expression(*, detail: str) -> NoReturn:
    """Raise a standardized expression error.

    Args:
        detail: Error detail.

    Raises:
        ValueError: Always.
    """
    msg = f"{INVALID_EXPRESSION_PREFIX} Detail: {detail}"
    raise ValueError(msg)


def _raise_compilation_error(*, detail: str) -> NoReturn:
    """Raise a standardized compilation error.

    Args:
        detail: Error detail.

    Raises:
        RuntimeError: Always.
    """
    msg = f"{COMPILATION_FAILED_PREFIX} Detail: {detail}"
    raise RuntimeError(msg)


def _raise_state_shape_error(*, expected: str, got: object) -> NoReturn:
    """Raise a standardized state shape/value error.

    Args:
        expected: Expected shape/format description.
        got: Observed shape/value.

    Raises:
        ValueError: Always.
    """
    msg = f"{INVALID_STATE_SHAPE_PREFIX} Expected {expected}. Got: {got!r}."
    raise ValueError(msg)


def _raise_parameter_error(*, detail: str) -> NoReturn:
    """Raise a standardized parameter/type error.

    Args:
        detail: Error detail.

    Raises:
        TypeError: Always.
    """
    msg = f"{INVALID_PARAMETERS_PREFIX} {detail}"
    raise TypeError(msg)


def _raise_unsupported_feature(*, feature: str, detail: str | None = None) -> NoReturn:
    """Raise a standardized unsupported feature error.

    Args:
        feature: Feature identifier.
        detail: Optional additional detail.

    Raises:
        UnsupportedFeatureError: Always.
    """
    raise UnsupportedFeatureError(feature=feature, detail=detail)


# -----------------------------------------------------------------------------
# Public compiled RHS container
# -----------------------------------------------------------------------------
class EvalFn(Protocol):
    """Callable RHS evaluator supporting runtime parameter kwargs.

    Accepts a flat ``(n_state,)`` state array and returns a flat
    ``(n_state,)`` derivative array in the same array namespace.
    """

    def __call__(  # ruff: ignore[undocumented-public-method]
        self, t: object, y: object, **params: object
    ) -> Float64Array: ...


class PytreeEvalFn(Protocol):
    """Callable RHS evaluator operating on shaped PyTree state dicts.

    Accepts ``y`` as a ``StateDict`` (mapping from state-template base name
    to a shaped array with the template's natural N-D shape) and returns a
    ``StateDict`` of the same structure containing the derivative.
    Enables the engine to skip the flatten/unflatten step entirely and
    expose the full tensor structure to JAX/XLA.
    """

    def __call__(  # ruff: ignore[undocumented-public-method]
        self, t: object, y: StateDict, **params: object
    ) -> StateDict: ...


class ReactionPropensityFn(Protocol):
    """Callable propensity evaluator for one named reaction/transition.

    Accepts ``y`` as a ``StateDict`` and returns an array shaped like the
    reaction's ``from_axes`` (one independent rate per source cell) --
    see :class:`CompiledReaction`.
    """

    def __call__(  # ruff: ignore[undocumented-public-method]
        self, t: object, y: StateDict, **params: object
    ) -> object: ...


class HistoryEvalFn(Protocol):
    """Callable RHS evaluator with history provider support.

    Accepts ``y`` as a ``StateDict`` and a ``history_provider`` object
    implementing a ``query(signal_id, body, **options)`` method.
    Returns a ``StateDict`` of derivatives.
    """

    def __call__(  # ruff: ignore[undocumented-public-method]
        self,
        t: object,
        y: StateDict,
        *,
        history_provider: HistoryProvider,
        **params: object,
    ) -> StateDict: ...


class BodyEvalFn(Protocol):
    """Callable that evaluates history signal bodies at ``(t, y, **params)``.

    Returns a mapping from ``signal_id`` to the evaluated body array/value.
    """

    def __call__(  # ruff: ignore[undocumented-public-method]
        self, t: object, y: StateDict, **params: object
    ) -> dict[int, object]: ...


@dataclass(frozen=True, slots=True)
class CompiledReactant:
    """Molecular reactant metadata aligned to an expanded reaction channel.

    The record is numerical-array neutral. Providers combine ``state_axes``
    with the enclosing reaction's channel coordinates and ``pinned`` indices
    to locate a state cell, then place ``order`` in their reactant-order
    matrix. Catalysts appear here even when their net stoichiometric change is
    zero.
    """

    state_base: str
    state_axes: tuple[str, ...]
    full_axes: tuple[str, ...]
    pinned: tuple[tuple[str, int], ...]
    order: int


@dataclass(frozen=True, slots=True)
class CompiledReaction:
    """Compiled propensity + axis bookkeeping for one named transition.

    Produced from :class:`op_system._reactions.ReactionArtifactIR` at
    compile time. A firing event at from-cell index ``i`` (in the natural
    N-D shape given by ``from_axes``) depletes 1 from ``from_base`` at that
    cell and adds 1 to ``to_base`` at the cell obtained by: keeping every
    axis in ``to_axes`` at ``i``'s value for that axis, and using the fixed
    coordinate index from ``pinned`` for every axis in ``pinned`` (this
    includes both axes that are wildcard on ``from_axes`` and pinned on
    ``to`` -- a "collapse to a fixed target" transition, where multiple
    source cells share one destination and the axis also appears in
    ``sum_axes`` -- and axes pinned on BOTH ``from`` and ``to``, a
    "point-to-point" shift between two specific coordinates on the same
    axis, e.g. a vaccination-dose-progression transition, which do NOT
    appear in ``sum_axes`` since there's only ever one source value on
    that axis). Consumers that need a single combined scatter/reduce
    target (e.g. an engine applying many simultaneous firings) sum over
    ``sum_axes`` when depositing into ``to_base`` -- op_system does not do
    that summation itself, since whether/how to combine simultaneous
    firings across a summed axis is an execution-semantics decision for
    the consumer, not a compile-time one.

    ``from_base`` is ``None`` for a SOURCE-ONLY (``from: null``) reaction
    -- an exogenous hazard with no compartment to deplete (e.g.
    cross-district case importation). A consumer must special-case this:
    skip every from-side depletion/clamp step and apply only the
    ``to_base`` scatter, using ``from_axes``/``full_axes`` (which are the
    ``to``-side template's own axes in this case, not a nonexistent
    ``from``-side one -- see ``ReactionArtifactIR``).

    An axis-wide ``coord_shift`` publishes one reaction per state template
    with a non-empty ``offsets``: the destination index on each offset axis
    is the source index plus its step (see ``offsets``). The destination
    cell is then built from ``to_axes`` (copied), ``pinned`` (fixed), and
    ``offsets`` (shifted), which together cover ``full_axes``.

    Examples:
        >>> import numpy as np
        >>> from op_system import compile_spec
        >>> compiled = compile_spec({
        ...     "kind": "transitions",
        ...     "state": ["S", "I"],
        ...     "transitions": [
        ...         {"name": "infect", "from": "S", "to": "I", "rate": "k"},
        ...     ],
        ... })
        >>> reaction = compiled.reactions[0]
        >>> float(
        ...     reaction.propensity_fn(
        ...         0.0, {"S": np.array(10.0), "I": np.array(0.0)}, k=0.2
        ...     )
        ... )
        2.0
        >>> reaction.time_varying_params, reaction.uses_time
        ((), False)
    """

    name: str
    from_base: str | None
    from_axes: tuple[str, ...]
    #: Every axis of ``from_base``'s true (unreduced) template, in
    #: declaration order, whether wildcard or pinned on this transition's
    #: ``from``-side selector -- ``from_axes`` plus any from-pinned axes.
    #: Consumers building a scatter-target index into ``to_base`` (assumed
    #: to share this axis order) should iterate ``full_axes``, not
    #: ``from_axes``, so a from-pinned axis's ``pinned`` entry is included.
    full_axes: tuple[str, ...]
    to_base: str
    to_axes: tuple[str, ...]
    #: Axes present in ``from_axes`` but not ``to_axes`` -- i.e. axes with
    #: multiple source values that get summed together when a firing event
    #: is deposited into ``to_base``. A from-pinned axis in ``pinned`` is
    #: NOT in ``sum_axes`` -- it has only one source value, nothing to sum.
    sum_axes: tuple[str, ...]
    #: ``(axis, coord_index)`` pairs -- the fixed to-side coordinate index
    #: for every axis pinned on ``to`` (both ``sum_axes`` entries and
    #: from-pinned "point-to-point" axes, see the class docstring).
    #: Coordinate indices, not strings, so consumers can index directly
    #: without a second coord->index lookup.
    pinned: tuple[tuple[str, int], ...]
    #: ``(axis, coord_index)`` pairs -- the fixed from-side coordinate
    #: index for every axis in ``full_axes`` but not ``from_axes`` (i.e.
    #: every axis this transition pins on its ``from``-side selector).
    #: Distinct from ``pinned``: for a point-to-point transition the same
    #: axis appears in both, but with DIFFERENT coordinate indices (the
    #: from-side one here, the to-side one there). A consumer needs this
    #: to build a depletion-target index into ``from_base`` -- the
    #: compiled ``propensity_fn`` already reads from this coordinate
    #: internally, but that isn't otherwise visible from the propensity
    #: array's own shape (``from_axes``).
    from_pinned: tuple[tuple[str, int], ...]
    #: Propensity evaluator: ``(t, y, **params) -> array`` shaped like
    #: ``from_axes`` -- one independent rate per source cell.
    propensity_fn: ReactionPropensityFn
    #: Molecular reactants for each expanded channel, including catalysts.
    #: Orders are independent of the net stoichiometric change.
    reactants: tuple[CompiledReactant, ...] = ()
    #: True when ``reactants`` covers every state the propensity reads: from
    #: an explicit ``reactants:`` or ``catalysts:`` list, from ``auto``
    #: inference, or because the rate reads no state. False when only the
    #: consumed-source fallback is known.
    reactants_complete: bool = False
    #: ``(axis, step)`` pairs for an axis-wide ``coord_shift`` reaction. Each
    #: axis is in ``from_axes`` but in none of ``to_axes``, ``pinned``, or
    #: ``sum_axes``: a firing at source index ``k`` on that axis deposits at
    #: index ``k + step``. When ``k + step`` is off the axis, the firing
    #: removes the source unit and deposits nothing (``boundary: absorb``);
    #: ``boundary: stay`` sources have zero propensity and never fire. Empty
    #: for every other reaction.
    offsets: tuple[tuple[str, int], ...] = ()
    #: Every axis of ``to_base``'s template, in declaration order. Index
    #: ``to_base`` with this order rather than ``full_axes`` (which is the
    #: source's order): they differ when an axis-less source deposits into a
    #: pinned cell of a templated state, or a templated source collapses into
    #: an axis-less state. ``None`` only on reactions built without it, in
    #: which case both templates share ``full_axes``.
    to_full_axes: tuple[str, ...] | None = None
    #: Target axes whose coordinate is a trailing propensity dimension, for
    #: routing (``X[imm:i] -> X[imm:j]``) and target-only fan-out
    #: (``I[age] -> X[age, imm:j]``) reactions. ``propensity_fn`` returns an
    #: array shaped ``from_axes + routed_axes``: the channel at source index
    #: ``i`` and target index ``j`` moves one unit from the source cell to
    #: the target cell whose routed coordinate is ``j``. A routed axis is in
    #: neither ``to_axes`` nor ``pinned``; when the routed axis is also a
    #: source axis it appears in ``sum_axes``, since many sources deposit
    #: into one target. Diagonal channels of a same-slice routing are
    #: masked to zero propensity. Empty for every other reaction.
    routed_axes: tuple[str, ...] = ()
    #: Every state selection the propensity reads, aligned to the channels
    #: like ``reactants`` with each ``order`` equal to 1. Published for a
    #: ``reactants: auto`` rate that is not a single product of states, such
    #: as a frequency-dependent force of infection; a reduction contributes
    #: one pinned entry per coordinate. Empty for every other reaction.
    dependencies: tuple[CompiledReactant, ...] = ()
    #: Whole-number bound on the propensity's total elasticity,
    #: ``sum_i |d log a / d log x_i|`` over ``dependencies``. Adaptive
    #: tau-leaping can bound each propensity's relative change from it.
    #: ``None`` unless ``dependencies`` is published.
    propensity_order: int | None = None
    #: True when ``dependencies`` and ``propensity_order`` describe the whole
    #: state dependence. ``reactants_complete`` stays false on these
    #: reactions, so a consumer that only understands reactants refuses
    #: adaptive tau-leaping rather than misreading them.
    dependencies_complete: bool = False
    #: Callback for engines that already resolved time tables. It retains the
    #: declared state/parameter shapes and synthesized constants; table grids
    #: must be replaced with their current-time slices before calling it.
    resolved_propensity_fn: ReactionPropensityFn | None = None
    #: Time-table names and their full axis order, limited to this reaction.
    time_varying_params: tuple[tuple[str, tuple[str, ...]], ...] = ()
    #: Declared factorize axes verified on this reaction's own propensity and
    #: source/destination mapping, independently of deterministic cancellations.
    independent_axes: tuple[str, ...] = ()
    #: True if the alias-expanded propensity explicitly reads continuous time.
    uses_time: bool = False


@dataclass(frozen=True, slots=True)
class CompiledRhs:
    """Container for a compiled RHS evaluation function.

    Instances produced by :func:`compile_rhs` retain a private reference to
    their source :class:`NormalizedRhs` so the container can be pickled and
    re-hydrated by re-running the compile pipeline on load. ``eval_fn``
    itself is a closure (and on the vectorized path captures compiled code
    objects), so it is dropped from the pickle and rebuilt by
    :func:`compile_rhs` in :meth:`__setstate__`. Round-tripping a
    ``CompiledRhs`` therefore costs one compile on load and yields a
    functionally equivalent instance whose ``eval_fn`` produces identical
    outputs for identical inputs.
    """

    state_names: tuple[str, ...]
    param_names: tuple[str, ...]
    eval_fn: EvalFn
    meta: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    operators: tuple[OperatorDescriptor, ...] = field(default_factory=tuple)
    factorize_axes: tuple[str, ...] = field(default_factory=tuple)
    # ``block_axes`` is set by :func:`compile_rhs` for every axis listed in
    # ``spec["factorize_axes"]`` that passes the IR separability check.
    # Excluded from equality and hash (it is derived from ``_rhs``) so that
    # two ``CompiledRhs`` instances compiled from the same ``NormalizedRhs``
    # continue to compare equal regardless of their ``block_axes`` content.
    block_axes: tuple[BlockAxisInfo, ...] = field(
        default_factory=tuple, compare=False, hash=False
    )
    # ``pytree_eval_fn`` is set when the vectorized compile path succeeds.
    # It accepts a ``StateDict`` (base → shaped array) and returns a
    # ``StateDict`` of derivatives, avoiding the flatten/unflatten step.
    # Excluded from equality, repr, and hash — it is a derived closure
    # rebuilt during ``__setstate__`` from ``_rhs``.
    pytree_eval_fn: PytreeEvalFn | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # ``template_shapes`` maps each state-template base name to its N-D shape.
    # Set when the vectorized compile path succeeds; ``None`` for the scalar
    # fallback.  Enables engines to build a PyTree y0 without knowing
    # vectorize internals.  Excluded from equality and hash (it is derived
    # from ``_rhs``).
    template_shapes: dict[str, tuple[int, ...]] | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # ``block_pytree_eval_fn`` is the PyTree eval fn compiled against the
    # block-stripped RHS (with the first declared factorize_axis removed).
    # Engines can vmap this over the block axis instead of calling the
    # monolithic ``pytree_eval_fn`` with axis-indexed state slices.
    # ``None`` when there are no factorize_axes or no pytree_eval_fn.
    block_pytree_eval_fn: PytreeEvalFn | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # ``block_template_shapes`` maps each state-template base name to its
    # per-block shape (block axis removed).  Mirrors ``template_shapes`` but
    # for the stripped compile.  ``None`` when ``block_pytree_eval_fn`` is
    # ``None``.
    block_template_shapes: dict[str, tuple[int, ...]] | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # ``history_requirements`` captures structured history-operator metadata
    # from the IR, including signal_id assignment. Empty tuple when no history
    # operators are present. Excluded from equality and hash (derived from
    # ``_rhs``).
    history_requirements: tuple[Mapping[str, object], ...] = field(
        default_factory=tuple, repr=False, compare=False, hash=False
    )
    # ``history_eval_fn`` is set when history_requirements is non-empty AND
    # the vectorized path succeeds. It wraps ``pytree_eval_fn`` to inject the
    # ``history_provider`` kwarg. Excluded from equality, repr, hash.
    history_eval_fn: HistoryEvalFn | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # ``body_eval_fn`` evaluates each history body expression independently of
    # provider query-side effects and returns ``{signal_id: body_value}``.
    # It is set iff ``history_eval_fn`` is set.
    body_eval_fn: BodyEvalFn | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # ``block_history_eval_fn`` mirrors ``history_eval_fn`` but wraps
    # ``block_pytree_eval_fn`` (the per-block-coord RHS).  Engines can
    # jax.vmap this over the block axis for history solves.
    # ``None`` when ``block_pytree_eval_fn`` or ``history_eval_fn`` is None.
    block_history_eval_fn: HistoryEvalFn | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # ``block_body_eval_fn`` mirrors ``body_eval_fn`` but for the per-block
    # compile.  Set iff ``block_history_eval_fn`` is set.
    block_body_eval_fn: BodyEvalFn | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # ``reactions`` holds one CompiledReaction per in-scope named
    # transition (see TransitionsRhs.reactions_ir / op_system._reactions).
    # Empty for ExprRhs and for transitions specs with no in-scope named
    # transitions. Excluded from equality, repr, and hash -- derived from
    # ``_rhs``, rebuilt during ``__setstate__``.
    reactions: tuple[CompiledReaction, ...] = field(
        default_factory=tuple, repr=False, compare=False, hash=False
    )
    # ``reaction_gaps`` lists the model dynamics with no entry in
    # ``reactions`` (see ``op_system._reactions.ReactionGap``): empty when
    # every transition has a compiled reaction. A consumer that executes only
    # ``reactions`` must reject a non-empty value or knowingly accept the
    # missing dynamics. Rebuilt during ``__setstate__``.
    reaction_gaps: tuple[ReactionGap, ...] = field(
        default_factory=tuple, repr=False, compare=False, hash=False
    )
    # Private: source spec retained for pickling. ``compile_rhs`` populates
    # this; direct constructions without ``_rhs`` are not picklable (the
    # ``eval_fn`` closure cannot be serialized) and will raise from
    # ``__getstate__``. Excluded from equality and repr so it doesn't leak
    # into the public surface.
    _rhs: NormalizedRhs | None = field(
        default=None, repr=False, compare=False, hash=False
    )
    # A detached, read-only snapshot of optional scientific annotations.
    # This is appended to retain positional constructor compatibility.
    param_meta: Mapping[str, ParameterDeclaration] = field(
        default_factory=lambda: MappingProxyType({})
    )
    state_meta: Mapping[str, StateDeclaration] = field(
        default_factory=lambda: MappingProxyType({})
    )
    axis_meta: Mapping[str, AxisDeclaration] = field(
        default_factory=lambda: MappingProxyType({})
    )
    observables: Mapping[str, CompiledObservable] = field(
        default_factory=lambda: MappingProxyType({}),
        compare=False,
        hash=False,
        repr=False,
    )

    gauges: GaugeInfo | None = field(default=None, compare=False, hash=False)
    gauge_fix: GaugeFixMap | None = field(default=None, compare=False, hash=False)

    impulses: tuple[CompiledImpulse, ...] = field(
        default=(), compare=False, hash=False, repr=False
    )

    @property
    def impulse_times(self) -> tuple[float, ...]:
        """Immutable recorded times; maps return right-continuous post-event states."""
        return tuple(event.time for event in self.impulses)

    def coordinate_view(self) -> StateCoordinateView:
        """Build deterministic evaluators in the declared state coordinates.

        Returns:
            An explicit view with initial-state encoders and natural-scale
            observations. The original evaluator/reactions remain natural.
        """
        from .coordinates import _build_state_coordinates  # ruff: ignore[import-outside-top-level]

        return _build_state_coordinates(self)

    def bind(
        self, params: Mapping[str, object]
    ) -> Callable[[object, object], Float64Array]:
        """Bind parameter values and return a 2-arg RHS: rhs(t, y) -> dydt.

        Args:
            params: Mapping of parameter names to values.

        Returns:
            A callable `rhs(t, y)` that evaluates the RHS with `params` fixed.
        """
        params_dict = dict(params)

        def rhs(t: object, y: object) -> Float64Array:
            return self.eval_fn(t, y, **params_dict)

        return rhs

    def __getstate__(self) -> dict[str, Any]:
        """Return picklable state.

        The compiled ``eval_fn`` is a closure (and on the vectorized path
        captures compiled :class:`types.CodeType` objects), which is not
        portably picklable. Instead we serialize just the source
        :class:`NormalizedRhs` and let :meth:`__setstate__` recompile.

        Raises:
            TypeError: If the source ``NormalizedRhs`` was not retained
                (i.e. the instance was constructed directly rather than
                via :func:`compile_rhs`).
        """
        if self._rhs is None:
            msg = (
                "CompiledRhs is not picklable: the source NormalizedRhs was "
                "not retained. Construct via compile_rhs() to produce a "
                "picklable CompiledRhs."
            )
            raise TypeError(msg)
        return {"_rhs": self._rhs}

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        """Restore by recompiling from the pickled :class:`NormalizedRhs`."""
        rhs = state["_rhs"]
        rebuilt = compile_rhs(rhs)
        # frozen+slots dataclass: bypass __setattr__ via object.__setattr__
        object.__setattr__(self, "state_names", rebuilt.state_names)
        object.__setattr__(self, "param_names", rebuilt.param_names)
        object.__setattr__(self, "param_meta", rebuilt.param_meta)
        object.__setattr__(self, "state_meta", rebuilt.state_meta)
        object.__setattr__(self, "axis_meta", rebuilt.axis_meta)
        object.__setattr__(self, "observables", rebuilt.observables)
        object.__setattr__(self, "impulses", rebuilt.impulses)
        object.__setattr__(self, "gauges", rebuilt.gauges)
        object.__setattr__(self, "gauge_fix", rebuilt.gauge_fix)
        object.__setattr__(self, "eval_fn", rebuilt.eval_fn)
        object.__setattr__(self, "meta", rebuilt.meta)
        object.__setattr__(self, "operators", rebuilt.operators)
        object.__setattr__(self, "factorize_axes", rebuilt.factorize_axes)
        object.__setattr__(self, "block_axes", rebuilt.block_axes)
        object.__setattr__(self, "pytree_eval_fn", rebuilt.pytree_eval_fn)
        object.__setattr__(self, "template_shapes", rebuilt.template_shapes)
        object.__setattr__(self, "block_pytree_eval_fn", rebuilt.block_pytree_eval_fn)
        object.__setattr__(self, "block_template_shapes", rebuilt.block_template_shapes)
        object.__setattr__(self, "history_requirements", rebuilt.history_requirements)
        object.__setattr__(self, "history_eval_fn", rebuilt.history_eval_fn)
        object.__setattr__(self, "body_eval_fn", rebuilt.body_eval_fn)
        object.__setattr__(self, "block_history_eval_fn", rebuilt.block_history_eval_fn)
        object.__setattr__(self, "block_body_eval_fn", rebuilt.block_body_eval_fn)
        object.__setattr__(self, "reactions", rebuilt.reactions)
        object.__setattr__(self, "reaction_gaps", rebuilt.reaction_gaps)
        object.__setattr__(self, "_rhs", rhs)


# -----------------------------------------------------------------------------
# AST validation (very conservative v1)
# -----------------------------------------------------------------------------

_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Load,
    ast.Name,
    ast.Constant,
    ast.Call,
    ast.Attribute,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.And,
    ast.Or,
    ast.BoolOp,
    ast.IfExp,
    # Subscripts are needed for shaped-parameter buffer access (``theta[5]``)
    # and for ``np.array``-style index expressions emitted by template
    # substitution.
    ast.Subscript,
    ast.Index,
    ast.Tuple,
)

_ALLOWED_CALL_ROOTS: tuple[str, ...] = ("np",)
_ALLOWED_CALL_FUNCS: frozenset[str] = frozenset({
    # NumPy scalar math; keep small initially.
    "abs",
    "exp",
    "expm1",
    "log",
    "log1p",
    "logaddexp",
    "log2",
    "log10",
    "sqrt",
    "maximum",
    "minimum",
    "clip",
    "where",
    # Trig and hyperbolic.
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "tanh",
    # Geometry-ish.
    "hypot",
    "arctan2",
})

_ALLOWED_HELPER_FUNCS: frozenset[str] = frozenset({"sum_state", "sum_prefix"})

_PLANNED_HISTORY_HELPERS: frozenset[str] = frozenset({
    "history",
    "delay",
    "convolve_history",
})


def _parse_expr(expr: str) -> ast.Expression:
    """Parse a Python expression and return the AST.

    Args:
        expr: Expression string.

    Returns:
        Parsed AST for the expression.
    """
    try:
        parsed = parse_expression_string(expr).ast
    except InvalidExpressionError as exc:
        _raise_invalid_expression(detail=exc.detail)
    return cast("ast.Expression", parsed)


def _validate_call(func: ast.AST, *, expr: str) -> None:
    if isinstance(func, ast.Attribute):
        if not isinstance(func.value, ast.Name):
            _raise_invalid_expression(detail=f"invalid call root in {expr!r}")
        root = str(func.value.id)
        name = str(func.attr)
        if root not in _ALLOWED_CALL_ROOTS or name not in _ALLOWED_CALL_FUNCS:
            _raise_invalid_expression(
                detail=f"{DISALLOWED_FUNCTION_CALL}: {root}.{name}"
            )
        return

    if isinstance(func, ast.Name):
        helper_name = str(func.id)
        if helper_name in _PLANNED_HISTORY_HELPERS:
            _raise_invalid_expression(
                detail=(
                    "history/delay operators are recognized but not yet "
                    f"implemented (helper={helper_name!r}); see issue #173"
                )
            )
        if helper_name not in _ALLOWED_HELPER_FUNCS:
            _raise_invalid_expression(
                detail=f"{DISALLOWED_FUNCTION_CALL}: {helper_name}"
            )
        return

    _raise_invalid_expression(detail=f"{ONLY_ATTRIBUTE_CALLS_ALLOWED} in {expr!r}")


def _validate_ast(tree: ast.AST, *, expr: str) -> None:
    """Validate that an expression AST only contains allowed constructs.

    Args:
        tree: Parsed expression AST.
        expr: Original expression string, for diagnostics.
    """
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            _raise_invalid_expression(
                detail=f"disallowed AST node {type(node).__name__} in {expr!r}"
            )

        if isinstance(node, ast.Name) and node.id in {"__import__", "__builtins__"}:
            _raise_invalid_expression(detail=f"disallowed name: {node.id!r}")

        if isinstance(node, ast.Attribute) and (
            not isinstance(node.value, ast.Name) or node.value.id != "np"
        ):
            _raise_invalid_expression(
                detail=f"{DISALLOWED_ATTRIBUTE_ACCESS} in {expr!r}"
            )
        if isinstance(node, ast.Call):
            _validate_call(node.func, expr=expr)


class _CompiledExpression(NamedTuple):
    """Validated generated code and its reusable environment-bound function."""

    code: CodeType
    function: Callable[..., object]
    names: tuple[str, ...]

    def __call__(self, env: Mapping[str, object]) -> object:
        """Evaluate with fresh values, retaining missing-name diagnostics.

        Returns:
            The generated expression's result.

        Raises:
            NameError: If a required symbol is missing from the environment.
        """
        try:
            arguments = [env[name] for name in self.names]
        except KeyError as exc:
            msg = f"name {exc.args[0]!r} is not defined"
            raise NameError(msg) from exc
        return self.function(*arguments)


def _compile_bound_expr(tree: ast.Expression, *, filename: str) -> _CompiledExpression:
    """Compile once; runtime calls bind explicit arguments without eval.

    Retain the original expression code for plan inspection. Parameters remain
    per-call values rather than mutable function globals, so independent calls
    cannot overwrite each other's bindings.

    Returns:
        Original code, a reusable function and its required environment names.
    """
    code = compile(tree, filename=filename, mode="eval")
    names = tuple(
        sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)})
    )
    function_tree = ast.Expression(
        body=ast.Lambda(
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg=name) for name in names],
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            ),
            body=tree.body,
        )
    )
    ast.fix_missing_locations(function_tree)
    function = eval(  # ruff: ignore[suspicious-eval-usage]
        compile(function_tree, filename=filename, mode="eval"),
        {"__builtins__": _SAFE_BUILTINS},
    )
    return _CompiledExpression(code, function, names)


def _prepare_expr(expr: str, expr_ir: Expr | None = None) -> _CompiledExpression:
    """Parse, validate, and compile a reusable expression function.

    Args:
        expr: Expression string.
        expr_ir: Optional typed IR expression to compile directly.

    Returns:
        Original inspection code, reusable function and ordered environment names.
    """
    tree = (
        ast.Expression(body=ir_to_ast_expr(expr_ir))
        if expr_ir is not None
        else _parse_expr(expr)
    )
    ast.fix_missing_locations(tree)
    _validate_ast(tree, expr=expr)
    try:
        return _compile_bound_expr(tree, filename="<op_system>")
    except (ValueError, TypeError, SyntaxError) as exc:  # pragma: no cover
        _raise_compilation_error(
            detail=f"failed to compile expression {expr!r}: {exc!r}"
        )


def _compile_expr(expr: str, expr_ir: Expr | None = None) -> CodeType:
    """Validate an expression and retain its original inspection code.

    Returns:
        Validated expression code, preserving the existing private validator API.
    """
    return _prepare_expr(expr, expr_ir).code


def _collect_alias_code(
    aliases: Mapping[str, str],
    aliases_ir: Mapping[str, Expr] | None = None,
) -> dict[str, _CompiledExpression]:
    """Compile alias expressions into code objects.

    Args:
        aliases: Mapping from alias name to expression string.
        aliases_ir: Optional mapping from alias name to typed IR.

    Returns:
        Dictionary mapping alias name to compiled code object.
    """
    ir_map = aliases_ir or {}
    return {
        name: _prepare_expr(expr, ir_map.get(name)) for name, expr in aliases.items()
    }


def _collect_eq_code(
    equations: Sequence[str],
    equations_ir: Sequence[Expr | None] | None = None,
    reserved_names: Iterable[str] = (),
) -> tuple[tuple[tuple[str, _CompiledExpression], ...], list[_CompiledExpression]]:
    """Compile equation expressions into code objects.

    Args:
        equations: Tuple of equation expression strings.
        equations_ir: Optional tuple of typed IR expressions, positionally
            aligned with ``equations``.
        reserved_names: Runtime names that generated CSE temporaries must avoid.

    Returns:
        CSE binding code objects plus equation code objects.
    """
    if (
        equations_ir
        and len(equations_ir) == len(equations)
        and all(expr is not None for expr in equations_ir)
    ):
        concrete_ir = tuple(expr for expr in equations_ir if expr is not None)
        bindings, rewritten = extract_common_subexpressions(
            concrete_ir,
            prefix="__op_system_cse_",
            reserved_names=reserved_names,
        )
        cse_code = tuple((name, _prepare_expr(name, expr)) for name, expr in bindings)
        eq_code = [  # ruff: ignore[reimplemented-starmap]
            _prepare_expr(expr_s, expr_ir)
            for expr_s, expr_ir in zip(equations, rewritten, strict=True)
        ]
        return cse_code, eq_code
    return (), [_prepare_expr(expr) for expr in equations]


def _evaluate_cse_bindings(
    cse_code: tuple[tuple[str, _CompiledExpression], ...],
    *,
    env: dict[str, object],
) -> None:
    """Evaluate CSE temporaries into ``env`` before equation evaluation."""
    for name, codeobj in cse_code:
        try:
            env[name] = codeobj(env)
        except NameError as exc:
            _raise_parameter_error(detail=f"unknown symbol in CSE binding: {exc!s}")
        except (ValueError, TypeError, ArithmeticError) as exc:
            _raise_invalid_expression(detail=f"CSE binding evaluation failed: {exc!r}")


def _resolve_aliases(
    alias_code: Mapping[str, _CompiledExpression],
    *,
    base_env: dict[str, object],
) -> dict[str, object]:
    """Evaluate aliases with simple dependency resolution.

    Supports aliases depending on state/params and on earlier aliases. Cycles or
    unresolved dependencies are reported as invalid expressions.

    Args:
        alias_code: Mapping from alias name to compiled code object.
        base_env: Base evaluation environment (e.g., state, params, numpy).

    Returns:
        A dictionary mapping alias name to its computed value.
    """
    pending = dict(alias_code)
    out: dict[str, object] = {}
    max_passes = max(1, len(pending))
    for _ in range(max_passes):
        progressed = False
        for name, codeobj in list(pending.items()):
            try:
                val = codeobj({**base_env, **out})
            except NameError:
                continue
            except (ValueError, TypeError, ArithmeticError) as exc:
                _raise_invalid_expression(
                    detail=f"alias {name!r} evaluation failed: {exc!r}"
                )
            out[name] = val
            del pending[name]
            progressed = True
        if not pending:
            return out
        if not progressed:
            break

    _raise_invalid_expression(
        detail=f"could not resolve alias dependencies: {sorted(pending.keys())}"
    )


def _validate_state_vector(y_arr: object, *, n_state: int) -> _Indexable:
    """Validate shape of the state vector.

    Returns:
        The original native state vector after shape validation; no coercion.
    """
    expected_shape = (n_state,)
    shape = getattr(y_arr, "shape", None)
    shape_tuple = tuple(shape) if shape is not None else None
    if shape_tuple != expected_shape:
        _raise_state_shape_error(expected=f"(n_state={n_state},)", got=shape)
    return cast("_Indexable", y_arr)


def _evaluate_equations(
    *,
    eq_code: list[_CompiledExpression],
    env: Mapping[str, object],
    xp: Any,  # ruff: ignore[any-type]
    state_dtype: object | None = None,
    state_device: object | None = None,
) -> Float64Array:
    """Evaluate equation code objects against an environment.

    Returns:
        Derivative vector aligned to the provided state ordering, in the
        same array namespace as ``xp`` (i.e. as the input ``y``).
    """
    out_vals: list[object] = []
    for codeobj in eq_code:
        try:
            val = codeobj(env)
        except NameError as exc:
            _raise_parameter_error(detail=f"unknown symbol in equation: {exc!s}")
        except (ValueError, TypeError, ArithmeticError) as exc:
            _raise_invalid_expression(detail=f"equation evaluation failed: {exc!r}")
        out_vals.append(val)

    array_values = [
        value
        if getattr(value, "dtype", None) is not None
        else xp.asarray(value, dtype=state_dtype, device=state_device)
        for value in out_vals
    ]
    return cast("Float64Array", xp.stack(array_values))


def _make_eval_fn(
    *,
    state_names: Sequence[str],
    aliases: Mapping[str, str],
    equations: Sequence[str],
    aliases_ir: Mapping[str, Expr] | None = None,
    equations_ir: Sequence[Expr | None] | None = None,
) -> EvalFn:
    """Build a namespace-polymorphic ``eval_fn(t, y, **params) -> dydt``.

    The compiled function infers its array namespace from the input ``y``
    through :func:`array_api_compat.array_namespace` at call time. No coercion is
    performed: producers hand in arrays of the desired backend and dtype,
    and outputs come back in that same namespace. This keeps the function
    natively callable under ``jax.jit`` / ``jax.vmap`` (tracers carry
    ``__array_namespace__``) without any wrapping for correctness.

    Returns:
        EvalFn: A callable ``(t, y, **params) -> dydt`` with the same
            namespace as ``y``.
    """
    n_state = len(state_names)
    name_to_idx = {s: i for i, s in enumerate(state_names)}
    alias_code = _collect_alias_code(aliases, aliases_ir)
    reserved_names = {*state_names, *aliases, "np", "t", "sum_state", "sum_prefix"}
    cse_code, eq_code = _collect_eq_code(
        equations,
        equations_ir,
        reserved_names=reserved_names,
    )

    def eval_fn(t: object, y: object, **params: object) -> Float64Array:
        xp = array_namespace(y)
        _check_numeric_dtype(xp, getattr(y, "dtype", None))
        y_arr = _validate_state_vector(y, n_state=n_state)

        t_val = _time_like(t, y_arr)
        env: dict[str, object] = {"np": xp, "t": t_val}
        for s, i in name_to_idx.items():
            env[s] = y_arr[i]
        env.update(params)

        def _sum_state() -> object:
            values = [v for k, v in env.items() if k in name_to_idx]
            if not values:
                return xp.asarray(
                    0.0, dtype=getattr(y, "dtype", None), device=_device(y)
                )
            return xp.sum(xp.stack(values))

        def _sum_prefix(prefix: object) -> object:
            pfx = str(prefix)
            values = [
                v for k, v in env.items() if k.startswith(pfx) and k in name_to_idx
            ]
            if not values:
                return xp.asarray(
                    0.0, dtype=getattr(y, "dtype", None), device=_device(y)
                )
            return xp.sum(xp.stack(values))

        env["sum_state"] = _sum_state
        env["sum_prefix"] = _sum_prefix

        if alias_code:
            env.update(_resolve_aliases(alias_code, base_env=env))
        if cse_code:
            _evaluate_cse_bindings(cse_code, env=env)

        return _evaluate_equations(
            eq_code=eq_code,
            env=env,
            xp=xp,
            state_dtype=getattr(y_arr, "dtype", None),
            state_device=_device(y_arr),
        )

    return eval_fn


def _time_like(time: object, reference: object) -> object:
    """Preserve native time graphs while placing generated scalars with states.

    Returns:
        A native time binding with the state's dtype and device.
    """
    xp = array_namespace(reference)
    if getattr(time, "dtype", None) is not None:
        try:
            same_namespace = array_namespace(time) is xp
        except TypeError:
            same_namespace = False
        if same_namespace:
            return xp.astype(time, getattr(reference, "dtype", None), copy=False)
    return xp.asarray(
        time, dtype=getattr(reference, "dtype", None), device=_device(reference)
    )


_HISTORY_REQUIRED_OPTIONS: dict[str, tuple[str, ...]] = {
    "history": ("lag",),
    "delay": ("tau",),
    "convolve_history": ("kernel", "window"),
}

_HISTORY_ALLOWED_OPTIONS: dict[str, tuple[str, ...]] = {
    "history": ("lag", "interpolation", "history_axis"),
    "delay": ("tau", "interpolation", "history_axis"),
    "convolve_history": (
        "kernel",
        "window",
        "kernel_params",
        "interpolation",
        "history_axis",
    ),
}


def _normalize_history_node(
    node: HistoryOp,
    *,
    cell_to_template: Mapping[str, tuple[str, tuple[str, ...]]] | None,
    lift_cell_ir_to_template: _HistoryLifter | None,
) -> HistoryOp:
    """Lift a per-cell history node to template form when mappings exist.

    Returns:
        Normalized history node in template coordinate space.
    """
    if not cell_to_template or lift_cell_ir_to_template is None:
        return node
    lifted = lift_cell_ir_to_template(node, cell_to_template=cell_to_template)
    return cast("HistoryOp", lifted)


def _history_key(node: HistoryOp) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    """Build stable de-dup key for a history node.

    Returns:
        Hashable key identifying semantically-equivalent history call sites.
    """
    body_repr = unparse_ir(node.body)
    options_tuple = tuple((k, unparse_ir(v)) for k, v in node.options)
    return (node.kind, body_repr, options_tuple)


def _history_requirement_record(
    *,
    signal_id: int,
    scope: str,
    node: HistoryOp,
) -> dict[str, object]:
    """Build a single history requirement payload record.

    Returns:
        Structured requirement record for one history signal.
    """
    options = {k: unparse_ir(v) for k, v in node.options}
    required = _HISTORY_REQUIRED_OPTIONS.get(node.kind, ())
    allowed = _HISTORY_ALLOWED_OPTIONS.get(node.kind, ())
    missing = tuple(k for k in required if k not in options)
    unknown = tuple(sorted(k for k in options if k not in allowed))
    return {
        "signal_id": signal_id,
        "scope": scope,
        "kind": node.kind,
        "signal_expr": unparse_ir(node.body),
        "options": options,
        "required_options": required,
        "missing_required_options": missing,
        "unknown_options": unknown,
    }


def _append_history_nodes(
    *,
    scope: str,
    expr: Expr,
    sink: list[dict[str, object]],
    context: _HistoryCollectContext,
) -> None:
    """Append first-seen history nodes from ``expr`` into ``sink``."""
    for node in walk(expr):
        if not isinstance(node, HistoryOp):
            continue
        normalized = _normalize_history_node(
            node,
            cell_to_template=context.cell_to_template,
            lift_cell_ir_to_template=context.lift_cell_ir_to_template,
        )
        key = _history_key(normalized)
        if key in context.seen_by_key:
            continue
        signal_id = len(sink)
        context.seen_by_key[key] = signal_id
        sink.append(
            _history_requirement_record(
                signal_id=signal_id,
                scope=scope,
                node=normalized,
            )
        )


def _reduce_ir_has_history(rhs: NormalizedRhs) -> bool:
    """Return whether any equation or alias IR can hold a history operator.

    Normalization records ``op_system_may_have_history`` from a text check of
    the raw spec, which avoids walking every cell's IR for specs that use no
    history helpers. Without the flag, walk the compact reduce-form IR,
    visiting subtrees shared across cells only once.
    """
    from op_system._ir import (  # ruff: ignore[import-outside-top-level]
        Apply,
        HistoryOp,
        Reduce,
    )

    flag = rhs.meta.get("op_system_may_have_history")
    if flag is False:
        return False
    if not rhs.equations_ir_reduce:
        return True
    stack: list[Expr] = [
        expression
        for expression in (*rhs.equations_ir_reduce, *rhs.aliases_ir_reduce.values())
        if expression is not None
    ]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, HistoryOp):
            return True
        if isinstance(node, Apply):
            stack.extend(node.args)
        elif isinstance(node, Reduce):
            stack.append(node.body)
    return False


def _history_requirements_from_ir(
    *,
    aliases_ir: Mapping[str, Expr] | None,
    equations_ir: Sequence[Expr | None] | None,
    cell_to_template: Mapping[str, tuple[str, tuple[str, ...]]] | None = None,
) -> tuple[dict[str, object], ...]:
    """Collect structured history-operator requirements from typed IR.

    Returns:
        Tuple of requirement records, each containing helper kind, body,
        signal_id, and normalized option expressions.
    """
    lift_cell_ir_to_template: _HistoryLifter | None = None
    if cell_to_template:
        from op_system._ir_lower import (  # ruff: ignore[import-outside-top-level]
            lift_cell_ir_to_template as _lift_cell_ir,
        )

        lift_cell_ir_to_template = _lift_cell_ir

    reqs: list[dict[str, object]] = []
    context = _HistoryCollectContext(
        seen_by_key={},
        cell_to_template=cell_to_template,
        lift_cell_ir_to_template=lift_cell_ir_to_template,
    )
    for alias_name, alias_expr in (aliases_ir or {}).items():
        _append_history_nodes(
            scope=f"alias:{alias_name}",
            expr=alias_expr,
            sink=reqs,
            context=context,
        )
    for eq_idx, eq_expr in enumerate(equations_ir or ()):
        if eq_expr is None:
            continue
        _append_history_nodes(
            scope=f"equation:{eq_idx}",
            expr=eq_expr,
            sink=reqs,
            context=context,
        )
    return tuple(reqs)


# -----------------------------------------------------------------------------
# Public compile API
# -----------------------------------------------------------------------------


def _interp_along_axis(  # ruff: ignore[too-many-arguments]
    t: object,
    ts: object,
    grid: object,
    *,
    axis: int,
    xp: Any,  # ruff: ignore[any-type]
    interpolation: str = "linear",
) -> object:
    """Interpolate ``grid`` along axis ``axis`` at scalar ``t``.

    For a 1-D ``grid`` of shape ``(N,)`` returns a scalar; for an N-D
    ``grid`` whose ``axis``-th dimension has length ``N`` returns an array
    with that dimension removed.  Boundary behaviour is constant
    extrapolation (clamp to the nearest end-point), matching
    :func:`numpy.interp`.

    Args:
        t: Scalar evaluation time.
        ts: Finite strictly increasing grid times of length N.
        grid: Array whose ``axis``-th dimension indexes ``ts``.
        axis: Position of the time axis within ``grid``'s shape.
        xp: Array-API namespace, derived from the input ``y`` by the
            caller through ``array_api_compat.array_namespace``.
        interpolation: ``linear`` (default) or right-continuous ``previous``.

    Returns:
        Interpolated value with ``grid``'s shape minus the ``axis`` slot.
    """
    ts_arr = xp.asarray(ts)
    grid_arr = xp.asarray(grid)
    if axis != 0:
        grid_arr = xp.moveaxis(grid_arr, axis, 0)
    n = ts_arr.shape[0]
    if n == 1:
        return grid_arr[0]
    t_val = xp.asarray(t)
    if interpolation == "previous":
        # ``searchsorted`` lowers to a loop in JAX.  Nesting that loop inside
        # an adaptive solver loop prevents XLA from compiling reverse-mode
        # gradients on CUDA.  Counting the grid points at or before ``t`` is
        # exactly ``searchsorted(..., side="right")`` for the validated,
        # strictly increasing time grid and remains trace-pure on each backend.
        raw_idx = xp.sum(ts_arr <= t_val)
        return grid_arr[xp.clip(raw_idx - 1, 0, n - 1)]
    raw_idx = xp.searchsorted(ts_arr, t_val, side="right")
    idx_right = xp.clip(raw_idx, 1, n - 1)
    idx_left = idx_right - 1
    t_left = ts_arr[idx_left]
    t_right = ts_arr[idx_right]
    span = t_right - t_left
    raw_w = (t_val - t_left) / xp.where(
        span == 0, xp.asarray(1.0, dtype=span.dtype), span
    )
    w = xp.clip(raw_w, 0.0, 1.0)
    g_left = grid_arr[idx_left]
    g_right = grid_arr[idx_right]
    if g_left.ndim > 0:
        w = xp.reshape(w, (1,) * g_left.ndim)
    return (1.0 - w) * g_left + w * g_right


def _wrap_eval_fn_for_time_varying(
    eval_fn: EvalFn,
    *,
    time_varying_params: tuple[tuple[str, tuple[str, ...]], ...],
    time_axis_name: str,
    axes_meta: tuple[Mapping[str, Any], ...],
    interpolation: str = "linear",
) -> EvalFn:
    """Wrap ``eval_fn`` so each time-varying name is interpolated at runtime.

    For each ``(name, full_axes)`` in ``time_varying_params`` the wrapper
    expects a single kwarg ``name`` whose shape matches ``full_axes``.  At
    every call the wrapper interpolates that array along the time-axis
    position using the time axis's declared coordinates as the grid, and
    re-injects the reduced-shape result under ``name`` before delegating to
    ``eval_fn``.

    The array namespace used for interpolation is derived from the input
    ``y`` at call time, so the wrapped callable remains namespace-poly-
    morphic and trace-pure (works directly under ``jax.jit`` / ``jax.vmap``
    when called with JAX arrays).

    Args:
        eval_fn: The unwrapped evaluator returned by the vectorized or
            scalar compile path.
        time_varying_params: Pairs ``(name, full_axes)`` declared
            time-varying by the spec.  Each ``full_axes`` tuple must
            contain ``time_axis_name``.
        time_axis_name: The configured time-axis name (default ``"time"``).
        axes_meta: Normalized axes records (each a mapping with ``name``
            and ``coords``).  Used to look up the time-axis ``coords``
            array baked into the wrapper closure as the interpolation grid.
        interpolation: Validated time-interpolation policy.

    Returns:
        A new `EvalFn` with the same shape contract as ``eval_fn``.
    """
    if not time_varying_params:
        return eval_fn
    # Bake the time-axis coords as plain numpy at compile time. ``xp.asarray``
    # at eval time will adopt them into the input namespace as needed.
    ts_lookup = {
        ax["name"]: np.asarray(ax["coords"], dtype=np.float64)
        for ax in axes_meta
        if ax.get("name") == time_axis_name
    }
    if time_axis_name not in ts_lookup:
        _raise_parameter_error(
            detail=(
                f"time-varying parameters declared but the configured time "
                f"axis {time_axis_name!r} is missing from the spec axes."
            )
        )
    ts = ts_lookup[time_axis_name]
    plan = tuple(
        (name, full_axes.index(time_axis_name))
        for name, full_axes in time_varying_params
    )

    def wrapped(t: object, y: object, **params: object) -> Float64Array:
        xp = array_namespace(y)
        for name, axis_pos in plan:
            if name not in params:
                _raise_parameter_error(
                    detail=(
                        f"time-varying parameter {name!r} requires the bare "
                        f"{name!r} kwarg at call time."
                    )
                )
            grid = params.pop(name)
            params[name] = _interp_along_axis(
                t,
                ts,
                grid,
                axis=axis_pos,
                xp=xp,
                interpolation=interpolation,
            )
        return eval_fn(t, y, **params)

    return wrapped


def _wrap_pytree_eval_fn_for_time_varying(
    eval_fn: PytreeEvalFn,
    *,
    time_varying_params: tuple[tuple[str, tuple[str, ...]], ...],
    time_axis_name: str,
    axes_meta: tuple[Mapping[str, Any], ...],
    interpolation: str = "linear",
) -> PytreeEvalFn:
    """Like :func:`_wrap_eval_fn_for_time_varying` but for PyTree eval fns.

    The only difference from the flat version is that ``xp`` is obtained
    from the first value in the incoming state dict rather than from the
    state array directly.

    Args:
        eval_fn: Unwrapped PyTree evaluator.
        time_varying_params: Same as for the flat wrapper.
        time_axis_name: Configured time-axis name.
        axes_meta: Normalized axes metadata records.
        interpolation: Validated time-interpolation policy.

    Returns:
        A new :class:`PytreeEvalFn` with the same PyTree shape contract.
    """
    if not time_varying_params:
        return eval_fn
    ts_lookup = {
        ax["name"]: np.asarray(ax["coords"], dtype=np.float64)
        for ax in axes_meta
        if ax.get("name") == time_axis_name
    }
    if time_axis_name not in ts_lookup:
        _raise_parameter_error(
            detail=(
                f"time-varying parameters declared but the configured time "
                f"axis {time_axis_name!r} is missing from the spec axes."
            )
        )
    ts = ts_lookup[time_axis_name]
    plan = tuple(
        (name, full_axes.index(time_axis_name))
        for name, full_axes in time_varying_params
    )

    def wrapped(t: object, y: StateDict, **params: object) -> StateDict:
        first_val = next(iter(y.values()))
        xp = array_namespace(first_val)
        for name, axis_pos in plan:
            if name not in params:
                _raise_parameter_error(
                    detail=(
                        f"time-varying parameter {name!r} requires the bare "
                        f"{name!r} kwarg at call time."
                    )
                )
            grid = params.pop(name)
            params[name] = _interp_along_axis(
                t,
                ts,
                grid,
                axis=axis_pos,
                xp=xp,
                interpolation=interpolation,
            )
        return eval_fn(t, y, **params)

    return wrapped


def _wrap_propensity_fn_for_synth_consts(
    propensity_fn: ReactionPropensityFn,
    synth_consts: Mapping[str, object] | None,
) -> ReactionPropensityFn:
    """Inject normalize-time synthesized constants into a propensity call.

    The propensity counterpart of :func:`_wrap_eval_fn_for_synth_consts`:
    coordinate masks and coordinate-shift matrices are supplied unless the
    caller passes them, cast to the state's namespace and dtype.

    Returns:
        ``propensity_fn`` unchanged when there are no constants, otherwise a
        wrapper with the same signature.
    """
    if not synth_consts:
        return propensity_fn
    consts = dict(synth_consts)

    def wrapped(t: object, y: StateDict, **params: object) -> object:
        first_val = next(iter(y.values()))
        xp = array_namespace(first_val)
        dtype = getattr(first_val, "dtype", None)
        for name, value in consts.items():
            if name not in params:
                params[name] = xp.asarray(value, dtype=dtype)
        return propensity_fn(t, y, **params)

    return wrapped


def _wrap_propensity_fn_for_time_varying(
    propensity_fn: ReactionPropensityFn,
    *,
    time_varying_params: tuple[tuple[str, tuple[str, ...]], ...],
    time_axis_name: str,
    axes_meta: tuple[Mapping[str, Any], ...],
    interpolation: str = "linear",
) -> ReactionPropensityFn:
    """Interpolate time-varying params before a reaction's propensity_fn runs.

    ``_build_reaction_artifacts`` compiles each reaction's propensity
    independently of ``_wrap_eval_fn_for_time_varying`` /
    ``_wrap_pytree_eval_fn_for_time_varying`` (it never calls either), so a
    rate referencing a ``[time, ...]``-shaped parameter (declared
    time-varying by subscripting it with the time axis, e.g.
    ``rate: "lambda_import[time, loc]"``) would otherwise reach the
    compiled propensity code as the raw, un-interpolated full grid array
    -- a shape mismatch against what that code actually expects (the
    time-stripped reduced shape, since ``_strip_time_axis_in_expr``
    already rewrote the expression to ``lambda_import[loc]`` upstream, the
    same rewrite the two eval_fn wrappers exist to make good on). Confirmed
    via a failing call before this fix: ``ValueError: cannot reshape
    array of size N into shape (...)``.

    The supplied plan contains only parameters referenced by this reaction's
    lowered, alias-expanded code. Unrelated tables are never interpolated.

    Returns:
        ``propensity_fn`` unchanged when no time-varying parameters are
        registered, otherwise a wrapper with the same signature that
        replaces each registered parameter with its interpolated
        current-``t`` slice before delegating.
    """
    if not time_varying_params:
        return propensity_fn
    ts_lookup = {
        ax["name"]: np.asarray(ax["coords"], dtype=np.float64)
        for ax in axes_meta
        if ax.get("name") == time_axis_name
    }
    if time_axis_name not in ts_lookup:
        _raise_parameter_error(
            detail=(
                f"time-varying parameters declared but the configured time "
                f"axis {time_axis_name!r} is missing from the spec axes."
            )
        )
    ts = ts_lookup[time_axis_name]
    plan = tuple(
        (name, full_axes.index(time_axis_name))
        for name, full_axes in time_varying_params
    )

    def wrapped(t: object, y: StateDict, **params: object) -> object:
        first_val = next(iter(y.values()))
        xp = array_namespace(first_val)
        for name, axis_pos in plan:
            if name in params:
                grid = params.pop(name)
                params[name] = _interp_along_axis(
                    t,
                    ts,
                    grid,
                    axis=axis_pos,
                    xp=xp,
                    interpolation=interpolation,
                )
        return propensity_fn(t, y, **params)

    return wrapped


def _parse_operator_descriptors(
    meta: Mapping[str, Any],
) -> tuple[OperatorDescriptor, ...]:
    """Parse raw ``meta["operators"]`` into typed :class:`OperatorDescriptor` instances.

    Returns:
        Tuple of :class:`OperatorDescriptor` instances, empty if no operators.
    """
    ops = meta.get("operators")
    if not ops:
        return ()
    result: list[OperatorDescriptor] = []
    for op in ops:
        if not isinstance(op, _MappingABC):
            continue
        axis_raw = op.get("axis")
        if not isinstance(axis_raw, str) or not axis_raw:
            continue
        kind_raw = op.get("kind")
        bc_raw = op.get("bc")
        name_raw = op.get("name")
        apply_to_raw = op.get("apply_to")
        direction_raw = op.get("direction")
        velocity_raw = op.get("velocity")
        rate_raw = op.get("rate")
        kernel_raw = op.get("kernel")
        kernel = (
            MappingProxyType(dict(kernel_raw))
            if isinstance(kernel_raw, _MappingABC)
            else None
        )
        apply_to = (
            tuple(apply_to_raw)
            if isinstance(apply_to_raw, (list, tuple))
            and all(isinstance(name, str) for name in apply_to_raw)
            else None
        )
        velocity = (
            velocity_raw
            if isinstance(velocity_raw, str)
            else float(velocity_raw)
            if isinstance(velocity_raw, (int, float))
            and not isinstance(velocity_raw, bool)
            else None
        )
        rate = (
            rate_raw
            if isinstance(rate_raw, str)
            else float(rate_raw)
            if isinstance(rate_raw, (int, float)) and not isinstance(rate_raw, bool)
            else None
        )
        result.append(
            OperatorDescriptor(
                axis=axis_raw,
                kind=kind_raw if isinstance(kind_raw, str) else None,
                bc=bc_raw if isinstance(bc_raw, str) else None,
                velocity=velocity,
                rate=rate,
                kernel=kernel,
                name=name_raw if isinstance(name_raw, str) else None,
                apply_to=apply_to,
                direction=direction_raw if isinstance(direction_raw, str) else None,
            )
        )
    return tuple(result)


def _parse_factorize_axes(meta: Mapping[str, Any]) -> tuple[str, ...]:
    """Parse ``meta["factorize_axes"]`` into a tuple of axis-name strings.

    Returns:
        Tuple of axis name strings; empty if not declared.
    """
    raw = meta.get("factorize_axes")
    if not raw:
        return ()
    return tuple(s for s in raw if isinstance(s, str))


def _wrap_eval_fn_for_synth_consts(
    eval_fn: EvalFn,
    synth_const_values: dict[str, Any],
) -> EvalFn:
    """Inject compile-time synthesized constants into every call to ``eval_fn``.

    Returns:
        A new :class:`EvalFn` that injects ``synth_const_values`` before
        delegating to the wrapped evaluator.
    """
    inner = eval_fn

    def wrapped(t: object, y: object, **params: object) -> Float64Array:
        # Cast synth-mask values to ``y``'s namespace and dtype so they
        # don't promote a float32 state buffer to float64 (or vice versa).
        xp = array_namespace(y)
        y_dtype = getattr(y, "dtype", None)
        for k, v in synth_const_values.items():
            if k in params:
                continue
            if y_dtype is not None:
                params[k] = xp.asarray(v, dtype=y_dtype)
            else:
                params[k] = xp.asarray(v)
        return inner(t, y, **params)

    return wrapped


def _wrap_pytree_eval_fn_for_synth_consts(
    eval_fn: PytreeEvalFn,
    synth_const_values: dict[str, Any],
) -> PytreeEvalFn:
    """Like :func:`_wrap_eval_fn_for_synth_consts` but for PyTree eval fns.

    Returns:
        A new :class:`PytreeEvalFn` that injects ``synth_const_values`` before
        delegating to the wrapped evaluator.
    """
    inner = eval_fn

    def wrapped(t: object, y: StateDict, **params: object) -> StateDict:
        first_val = next(iter(y.values()))
        xp = array_namespace(first_val)
        y_dtype = getattr(first_val, "dtype", None)
        for k, v in synth_const_values.items():
            if k in params:
                continue
            if y_dtype is not None:
                params[k] = xp.asarray(v, dtype=y_dtype)
            else:
                params[k] = xp.asarray(v)
        return inner(t, y, **params)

    return wrapped


def _make_history_eval_fn(pytree_eval_fn: PytreeEvalFn) -> HistoryEvalFn:
    """Wrap pytree_eval_fn to inject history_provider.query as __hist_query.

    Returns:
        History-aware wrapper that forwards ``history_provider.query`` as
        ``__hist_query``.
    """

    def history_eval_fn(
        t: object, y: StateDict, *, history_provider: HistoryProvider, **params: object
    ) -> StateDict:
        query_fn = history_provider.query
        return pytree_eval_fn(t, y, __hist_query=query_fn, **params)

    return history_eval_fn


def _make_body_eval_fn(history_eval_fn: HistoryEvalFn) -> BodyEvalFn:
    """Wrap history_eval_fn to expose evaluated history signal bodies.

    Returns:
        Callable returning ``{signal_id: body_value}``.
    """

    def body_eval_fn(t: object, y: StateDict, **params: object) -> dict[int, object]:
        signal_values: dict[int, object] = {}

        class _CollectorProvider:
            @staticmethod
            def query(signal_id: int, body: object, **options: object) -> object:
                del options
                signal_values[signal_id] = body
                try:
                    xp = array_namespace(body)
                except TypeError:
                    return np.zeros_like(body)
                return xp.zeros_like(body)

        history_eval_fn(
            t,
            y,
            history_provider=_CollectorProvider(),
            **params,
        )
        return signal_values

    return body_eval_fn


def _warn_on_deprecated_xp(xp: object | None) -> None:
    """Emit the compile_rhs deprecation warning for compile-time xp."""
    if xp is None:
        return
    warnings.warn(
        "compile_rhs(xp=...) is deprecated and ignored. The compiled "
        "eval_fn now infers its array namespace from the input `y` with "
        "array_api_compat; pass JAX arrays for a "
        "JAX-native call, NumPy arrays for a NumPy call. The `xp` "
        "kwarg will be removed in a future release.",
        DeprecationWarning,
        stacklevel=2,
    )


def _validate_rhs_type(rhs: NormalizedRhs) -> None:
    """Ensure compile_rhs received a supported normalized RHS variant."""
    if isinstance(rhs, (ExprRhs, TransitionsRhs)):
        return
    _raise_unsupported_feature(
        feature=f"rhs type={type(rhs).__name__}",
        detail="Only ExprRhs and TransitionsRhs are supported in v1.",
    )


def _validate_history_kinds(
    history_requirements: tuple[dict[str, object], ...],
) -> None:
    """Reject history kinds that still require engine-managed buffers."""
    if not any(req["kind"] in {"history", "delay"} for req in history_requirements):
        return
    _raise_unsupported_feature(
        feature="history operators",
        detail=(
            "History/delay operators require engine-managed state history "
            "buffers and are not implemented yet (issue #173). "
            f"history_requirements={history_requirements!r}"
        ),
    )


def _enforce_vector_plan_for_axes(
    *,
    rhs: NormalizedRhs,
    vec: Any,  # ruff: ignore[any-type]
    plan: object,
) -> None:
    """Raise when an axis-indexed spec fails vector-plan construction."""
    if plan is not None:
        return
    axes_meta_check = (
        rhs.meta.get("axes") if isinstance(rhs.meta, _MappingABC) else None
    )
    bail_reason = vec.last_vector_plan_bail_reason() or ""
    if (
        axes_meta_check
        and bail_reason != "scalar (non-wildcard) state template present"
    ):
        _raise_unsupported_feature(
            feature="vectorized eval path",
            detail=(
                f"Spec declares axes but the vectorizer could not build a "
                f"plan: {bail_reason}. All axis-indexed specs must use the "
                f"vectorized path. If this expression pattern should be "
                f"supported, please file an issue referencing issue #160."
            ),
        )


def _build_primary_eval_artifacts(
    rhs: NormalizedRhs,
) -> tuple[
    Any,
    Any,
    EvalFn | None,
    PytreeEvalFn | None,
    dict[str, tuple[int, ...]] | None,
]:
    """Build vector plan and derive primary eval callables.

    Returns:
        Tuple of ``(vec_module, plan, eval_fn, pytree_eval_fn, template_shapes)``.
    """
    vec = importlib.import_module("op_system._vectorize")
    plan = vec.build_vector_plan(rhs)
    _enforce_vector_plan_for_axes(rhs=rhs, vec=vec, plan=plan)

    # Specs with no axes keep the scalar evaluator for ``eval_fn`` (its
    # parameter and alias-cycle diagnostics); their plan still supplies the
    # PyTree evaluator, template shapes, and reaction layout. Such specs have
    # no time axis or coordinate masks, so they need no eval wrappers.
    has_axes = (
        bool(rhs.meta.get("axes")) if isinstance(rhs.meta, _MappingABC) else False
    )
    eval_fn: EvalFn | None = (
        vec.make_vectorized_eval_fn(plan) if plan is not None and has_axes else None
    )
    pytree_eval_fn: PytreeEvalFn | None = (
        vec.make_pytree_eval_fn(plan) if plan is not None else None
    )
    template_shapes: dict[str, tuple[int, ...]] | None = (
        {tpl.base: tpl.shape for tpl in plan.state_templates}
        if plan is not None
        else None
    )
    return vec, plan, eval_fn, pytree_eval_fn, template_shapes


def _validate_propensity_shapes(
    state: StateDict,
    shapes: tuple[tuple[str, tuple[int, ...]], ...],
    reaction_name: str,
) -> None:
    """Validate static shapes without inspecting values or transferring arrays.

    Raises:
        ValueError: A supplied state has undeclared dimensions.
    """
    for base, expected in shapes:
        if base in state:
            received = tuple(getattr(state[base], "shape", ()))
            if received != expected:
                msg = (
                    f"Reaction {reaction_name!r} state {base!r} expected shape "
                    f"{expected}, received {received}. Declare a batch axis "
                    "in the specification for independent replicates."
                )
                raise ValueError(msg)


def _reaction_buffer_plan(
    code: CodeType,
    recipes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
) -> tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...]:
    """Return only buffer recipes read by the alias-expanded compiled expression."""
    return tuple(recipe for recipe in recipes if f"{recipe[0]}_buf" in code.co_names)


def _make_propensity_fn(  # ruff: ignore[too-many-arguments]
    code: CodeType,
    *,
    param_recipes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
    extra_param_buffers: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
    state_bases: tuple[str, ...],
    state_shapes: tuple[tuple[str, tuple[int, ...]], ...],
    reaction_name: str,
    broadcast_shape: tuple[int, ...] | None = None,
) -> ReactionPropensityFn:
    """Wrap a compiled propensity code object as a callable.

    Mirrors the env-assembly convention ``_vectorize.make_pytree_eval_fn``
    uses (``{base}_buf`` for state/shaped-param buffers, ``t``/params
    merged directly), so propensity expressions compose with the same
    parameter-passing contract as the deterministic eval fns.

    Args:
        code: Compiled propensity code object.
        param_recipes: Shaped-parameter buffer recipes.
        extra_param_buffers: Extra shaped-parameter buffer recipes.
        state_bases: Every state base name in the spec (used only to find
            an array to detect numpy vs. jax from -- see ``xp`` below).
        state_shapes: Declared shapes, without undeclared batch dimensions.
        reaction_name: Reaction label used in shape diagnostics.
        broadcast_shape: For a SOURCE-ONLY reaction only (``from_base is
            None``), the resolved ``(len(coord) for axis in from_axes)``
            shape to force the result to. A normal (depleting) reaction's
            propensity is ``rate * from_state``, and ``from_state`` is
            always full-shaped, so ordinary broadcasting during that
            multiplication already guarantees a full-shaped result. A
            source-only reaction's propensity is the bare rate with no
            such multiplication -- if the rate expression doesn't
            reference every axis in ``from_axes`` (e.g. an importation
            hazard that varies by ``loc`` but not ``age``),
            ``lower_to_vector_ast``'s result is only broadcastABLE
            against ``from_axes`` (per its own docstring), not
            necessarily shaped exactly like it, which would silently
            violate ``CompiledReaction.from_axes``'s "shape of the
            compiled propensity" contract for exactly this case. ``None``
            for every other reaction (the ordinary case needs no explicit
            broadcast).

    Returns:
        A :class:`ReactionPropensityFn` evaluating ``code`` against ``y``
        and ``params``.
    """

    def propensity_fn(t: object, y: StateDict, **params: object) -> object:
        _validate_propensity_shapes(y, state_shapes, reaction_name)
        first_val = (
            y[state_bases[0]]
            if state_bases
            else cast("Float64Array", next(iter(params.values())))
        )
        xp = array_namespace(first_val)
        env: dict[str, object] = {"np": xp, "t": xp.asarray(t)}
        env.update(params)
        for base, names, shape in param_recipes:
            if all(n in params for n in names):
                env[f"{base}_buf"] = xp.reshape(
                    xp.asarray([params[n] for n in names]), shape
                )
            elif base in params:
                env[f"{base}_buf"] = xp.reshape(xp.asarray(params[base]), shape)
        for base, _axes, shape in extra_param_buffers:
            if base in params:
                env[f"{base}_buf"] = xp.reshape(xp.asarray(params[base]), shape)
        states = {base: y[base] for base in state_bases if base in y}
        env.update({f"{base}_buf": value for base, value in states.items()})
        _bind_sum_state(env, state_bases, xp)
        _bind_quadrature_weights(env, first_val, xp)
        # Rates reference axis-less states by bare name.
        env.update({
            base: value
            for base, value in states.items()
            if not getattr(value, "shape", ())
        })
        try:
            result = eval(code, {"__builtins__": _SAFE_BUILTINS}, env)  # ruff: ignore[suspicious-eval-usage]
        except (NameError, ValueError, TypeError, ArithmeticError) as exc:
            msg = f"reaction propensity evaluation failed: {exc!r}"
            raise ValueError(msg) from exc
        if broadcast_shape is not None:
            result = xp.broadcast_to(xp.asarray(result), broadcast_shape)
        return result

    return propensity_fn


def _compiled_reactant(
    reactant: ReactionReactantIR, axis_coords: Mapping[str, tuple[str, ...]]
) -> CompiledReactant:
    """Index a reactant's pinned coordinates against the spec's axes.

    Returns:
        The reactant with integer coordinate indices.
    """
    return CompiledReactant(
        state_base=reactant.state_base,
        state_axes=reactant.state_axes,
        full_axes=reactant.full_axes,
        pinned=tuple(
            (axis, axis_coords[axis].index(coord)) for axis, coord in reactant.pinned
        ),
        order=reactant.order,
    )


class _ReactionArtifacts(NamedTuple):
    """Compiled reactions and the dynamics left without one."""

    reactions: tuple[CompiledReaction, ...]
    gaps: tuple[ReactionGap, ...]


def _reaction_independent_axes(
    reaction: ReactionArtifactIR, candidates: tuple[str, ...]
) -> tuple[str, ...]:
    """Prove each declared batch axis for a single reaction before cancellation.

    Returns:
        Axes preserving local state reads and source/destination coordinates.
    """
    result = []
    for axis in candidates:
        if (
            axis not in reaction.from_axes
            or axis not in reaction.to_axes
            or axis
            in {
                *reaction.routed_axes,
                *dict(reaction.offsets),
                *dict(reaction.pinned),
                *dict(reaction.from_pinned),
            }
        ):
            continue
        try:
            _check_expr_separable(
                reaction.propensity_ir_reduce, axis, label=reaction.name
            )
        except UnsupportedFeatureError:
            continue
        result.append(axis)
    return tuple(result)


def _build_reaction_artifacts(  # ruff: ignore[complex-structure, too-many-locals, too-many-statements]
    *,
    rhs: NormalizedRhs,
    plan: Any,  # ruff: ignore[any-type]
    vec: Any,  # ruff: ignore[any-type]
) -> _ReactionArtifacts:
    """Compile each in-scope named transition's reaction artifact.

    Opportunistic like ``_build_history_artifacts``: a reaction whose
    propensity fails to lower/compile is omitted rather than failing the
    whole compile (matches how ``TransitionsRhs.reactions_ir`` itself
    already omits out-of-scope transitions -- see ``op_system._reactions``).
    Every omission, here or at normalization, is reported as a
    :class:`~op_system._reactions.ReactionGap`.

    Returns:
        ``(reactions, gaps)``: one :class:`CompiledReaction` per
        successfully-compiled reaction, in declaration order, and one gap
        per transition without one. An ``ExprRhs`` yields a single
        ``expr_spec`` gap.
    """
    if isinstance(rhs, ExprRhs):
        return _ReactionArtifacts(
            (),
            (
                ReactionGap(
                    origin="equations",
                    name=None,
                    source=None,
                    target=None,
                    reason="expr_spec",
                ),
            ),
        )
    reactions_ir = getattr(rhs, "reactions_ir", ())
    gaps: list[ReactionGap] = list(getattr(rhs, "reaction_gaps_ir", ()))
    axes_meta = (
        rhs.meta.get("axes") if isinstance(rhs.meta, _MappingABC) else None
    ) or ()
    if not reactions_ir or plan is None:
        gaps.extend(reaction_gap_for(r, "unsupported_layout") for r in reactions_ir)
        return _ReactionArtifacts((), tuple(gaps))

    time_varying_params = rhs.time_varying_params
    time_axis_name = str(rhs.meta.get("time_axis", "time"))

    axis_coords: dict[str, tuple[str, ...]] = {}
    axis_types: dict[str, str] = {}
    axis_weights: dict[str, tuple[float, ...]] = {}
    reducible_axes_set: set[str] = set()
    for ax in axes_meta:
        if not isinstance(ax, _MappingABC):
            continue
        coords = ax.get("coords")
        if not coords:
            continue
        name = ax["name"]
        axis_coords[name] = tuple(str(c) for c in coords)
        ax_type = str(ax.get("type", "categorical")).strip().lower()
        axis_types[name] = ax_type
        if ax_type in {"categorical", "ordinal"}:
            reducible_axes_set.add(name)
        deltas = ax.get("deltas")
        if deltas:
            axis_weights[name] = tuple(float(d) for d in deltas)

    buffer_axes: dict[str, tuple[str, ...]] = {
        tpl.base: tpl.axes for tpl in rhs.state_templates
    }
    shaped_param_axes: dict[str, tuple[str, ...]] = {
        name: tuple(ax_tuple) for name, ax_tuple in rhs.shaped_params if ax_tuple
    }

    context = vec._LoweringContext(  # ruff: ignore[private-member-access]
        buffer_axes=buffer_axes,
        axis_names=frozenset(axis_coords),
        reducible_axes=frozenset(reducible_axes_set),
        axis_weights=axis_weights or None,
        axis_coords=axis_coords,
        axis_types=axis_types,
        shaped_param_axes=shaped_param_axes or None,
    )

    param_recipes = tuple(
        (buf.base, buf.expanded_names, buf.shape)
        for buf in plan.param_templates
        if buf.axes
    )
    extra_param_buffers = plan.extra_param_buffers
    state_bases = tuple(tpl.base for tpl in rhs.state_templates)
    synth_consts = rhs.meta.get("op_system_synth_constants")
    if not isinstance(synth_consts, _MappingABC):
        synth_consts = None

    out: list[CompiledReaction] = []
    for r in reactions_ir:
        # Reduce-preserving form, NOT propensity_ir_full: lower_to_vector_ast
        # has native Reduce-node lowering (the same path the deterministic
        # equations use for e.g. apply_along-over-a-kernel force-of-infection
        # terms). propensity_ir_full is pre-expanded via
        # expand_reduce_pointwise at template-symbolic scope (no concrete
        # lhs_assignment coordinate), which produces malformed
        # AxisIndex(axis='', ...) subscripts for a Reduce whose bound axis
        # coincides with the target's own free axis -- confirmed by
        # comparing against the deterministic tpl_uniform path, which
        # compiles correctly for the identical rate expression because it
        # never uses propensity_ir_full's equivalent for Reduce-bearing
        # rates in the first place.
        # A routed target coordinate is a trailing channel dimension.
        route_labels = tuple(routed_axis_label(ax, r.from_axes) for ax in r.routed_axes)
        expression = vec._compile_ir_expr(  # ruff: ignore[private-member-access]
            r.propensity_ir_reduce,
            target_axes=r.from_axes + route_labels,
            context=context,
            filename="<op_system_reaction>",
            axis_alias={
                label: ax
                for label, ax in zip(route_labels, r.routed_axes, strict=True)
                if label != ax
            },
        )
        if expression is None:
            # Opportunistic: omit, don't fail the whole compile.
            gaps.append(reaction_gap_for(r, "compile_failed"))
            continue
        # Reaction introspection and callback assembly retain the code-object
        # contract; cached vector-expression functions are used by RHS plans.
        code = expression.code

        try:
            pinned = tuple(
                (axis, axis_coords[axis].index(coord)) for axis, coord in r.pinned
            )
            from_pinned = tuple(
                (axis, axis_coords[axis].index(coord)) for axis, coord in r.from_pinned
            )
            reactants, dependencies = (
                tuple(_compiled_reactant(entry, axis_coords) for entry in group)
                for group in (r.reactants, r.dependencies)
            )
        except (KeyError, ValueError):
            # Axis/coord not resolvable against this spec's axes.
            gaps.append(reaction_gap_for(r, "compile_failed"))
            continue

        resolved_fn = _wrap_propensity_fn_for_synth_consts(
            _make_propensity_fn(
                code,
                param_recipes=_reaction_buffer_plan(code, param_recipes),
                extra_param_buffers=_reaction_buffer_plan(code, extra_param_buffers),
                state_bases=state_bases,
                state_shapes=tuple(
                    (tpl.base, tpl.shape) for tpl in rhs.state_templates
                ),
                reaction_name=r.name,
                broadcast_shape=(
                    tuple(
                        len(axis_coords[axis]) for axis in r.from_axes + r.routed_axes
                    )
                    if r.from_base is None or r.routed_axes
                    else None
                ),
            ),
            synth_consts,
        )
        out.append(
            CompiledReaction(
                name=r.name,
                from_base=r.from_base,
                from_axes=r.from_axes,
                full_axes=r.full_axes,
                to_base=r.to_base,
                to_axes=r.to_axes,
                sum_axes=tuple(
                    ax
                    for ax in r.from_axes
                    if ax not in r.to_axes and ax not in dict(r.offsets)
                ),
                offsets=r.offsets,
                to_full_axes=r.to_full_axes,
                routed_axes=r.routed_axes,
                pinned=pinned,
                from_pinned=from_pinned,
                reactants=reactants,
                reactants_complete=r.reactants_complete,
                dependencies=dependencies,
                propensity_order=r.propensity_order,
                dependencies_complete=r.dependencies_complete,
                resolved_propensity_fn=resolved_fn,
                time_varying_params=tuple(
                    entry
                    for entry in time_varying_params
                    if entry[0] in code.co_names or f"{entry[0]}_buf" in code.co_names
                ),
                independent_axes=_reaction_independent_axes(
                    r, tuple(rhs.meta.get("factorize_axes") or ())
                ),
                uses_time="t" in code.co_names,
                propensity_fn=_wrap_propensity_fn_for_time_varying(
                    resolved_fn,
                    time_varying_params=tuple(
                        entry
                        for entry in time_varying_params
                        if entry[0] in code.co_names
                        or f"{entry[0]}_buf" in code.co_names
                    ),
                    time_axis_name=time_axis_name,
                    axes_meta=tuple(axes_meta),
                    interpolation=str(rhs.meta.get("time_interpolation", "linear")),
                ),
            )
        )
    return _ReactionArtifacts(tuple(out), tuple(gaps))


def _cell_to_template_from_plan(plan: Any) -> dict[str, tuple[str, tuple[str, ...]]]:  # ruff: ignore[any-type]
    """Build mapping from expanded cell names to ``(template_base, axes)``.

    Returns:
        Mapping used to lift per-cell IR to template IR for stable signal ids.
    """
    if plan is None:
        return {}
    out: dict[str, tuple[str, tuple[str, ...]]] = {}
    for group_name in ("state_templates", "alias_templates"):
        for tpl in getattr(plan, group_name, ()):
            for cell_name in getattr(tpl, "expanded_names", ()):
                out[cell_name] = (tpl.base, tpl.axes)
    return out


def _build_history_artifacts(
    *,
    rhs: NormalizedRhs,
    plan: Any,  # ruff: ignore[any-type]
    pytree_eval_fn: PytreeEvalFn | None,
) -> tuple[tuple[dict[str, object], ...], HistoryEvalFn | None, BodyEvalFn | None]:
    """Build history requirements and optional history/body evaluators.

    Returns:
        Tuple of ``(history_requirements, history_eval_fn, body_eval_fn)``.
    """
    history_requirements = (
        _history_requirements_from_ir(
            aliases_ir=rhs.aliases_ir,
            equations_ir=rhs.equations_ir,
            cell_to_template=_cell_to_template_from_plan(plan),
        )
        if _reduce_ir_has_history(rhs)
        else ()
    )
    if not history_requirements or pytree_eval_fn is None:
        return history_requirements, None, None
    history_eval_fn = _make_history_eval_fn(pytree_eval_fn)
    return history_requirements, history_eval_fn, _make_body_eval_fn(history_eval_fn)


def _build_block_history_artifacts(
    *,
    block_pytree_eval_fn: PytreeEvalFn | None,
    history_requirements: tuple[dict[str, object], ...],
) -> tuple[HistoryEvalFn | None, BodyEvalFn | None]:
    """Build per-block history/body evaluators when available.

    Returns:
        Tuple of ``(block_history_eval_fn, block_body_eval_fn)``.
    """
    if block_pytree_eval_fn is None or not history_requirements:
        return None, None
    blk_hist_fn = _make_history_eval_fn(block_pytree_eval_fn)
    return blk_hist_fn, _make_body_eval_fn(blk_hist_fn)


def _wrap_time_varying_artifacts(
    *,
    rhs: NormalizedRhs,
    eval_fn: EvalFn,
    pytree_eval_fn: PytreeEvalFn | None,
) -> tuple[EvalFn, PytreeEvalFn | None]:
    """Apply time-varying parameter wrappers to eval artifacts.

    Returns:
        Wrapped ``(eval_fn, pytree_eval_fn)`` pair.
    """
    time_axis_name = str(rhs.meta.get("time_axis", "time"))
    axes_meta = tuple(rhs.meta.get("axes") or ())
    wrapped_eval_fn = _wrap_eval_fn_for_time_varying(
        eval_fn,
        time_varying_params=rhs.time_varying_params,
        time_axis_name=time_axis_name,
        axes_meta=axes_meta,
        interpolation=str(rhs.meta.get("time_interpolation", "linear")),
    )
    wrapped_pytree_eval_fn = pytree_eval_fn
    if wrapped_pytree_eval_fn is not None:
        wrapped_pytree_eval_fn = _wrap_pytree_eval_fn_for_time_varying(
            wrapped_pytree_eval_fn,
            time_varying_params=rhs.time_varying_params,
            time_axis_name=time_axis_name,
            axes_meta=axes_meta,
            interpolation=str(rhs.meta.get("time_interpolation", "linear")),
        )
    return wrapped_eval_fn, wrapped_pytree_eval_fn


def _apply_synth_const_wrappers(
    *,
    rhs: NormalizedRhs,
    eval_fn: EvalFn,
    pytree_eval_fn: PytreeEvalFn | None,
) -> tuple[EvalFn, PytreeEvalFn | None, Mapping[str, object] | None]:
    """Inject normalize-time synthesized constants into eval artifacts.

    Returns:
        Tuple ``(eval_fn, pytree_eval_fn, synth_consts_mapping_or_none)``.
    """
    synth_consts = rhs.meta.get("op_system_synth_constants")
    if not isinstance(synth_consts, _MappingABC) or not synth_consts:
        return eval_fn, pytree_eval_fn, None

    synth_const_values = dict(synth_consts)
    wrapped_eval_fn = _wrap_eval_fn_for_synth_consts(eval_fn, synth_const_values)
    wrapped_pytree_eval_fn = pytree_eval_fn
    if wrapped_pytree_eval_fn is not None:
        wrapped_pytree_eval_fn = _wrap_pytree_eval_fn_for_synth_consts(
            wrapped_pytree_eval_fn,
            synth_const_values,
        )
    return (
        wrapped_eval_fn,
        wrapped_pytree_eval_fn,
        cast("Mapping[str, object]", synth_consts),
    )


def _scalar_history_eval_unavailable() -> EvalFn:
    """Return a sentinel eval_fn for history specs without scalar support."""

    def eval_fn(*_args: object, **_kwargs: object) -> NoReturn:
        message = (
            "scalar eval_fn is not available for specs containing "
            "history operators (e.g. convolve_history); use "
            "history_eval_fn(t, y, history_provider=..., **params) "
            "instead."
        )
        raise NotImplementedError(message)

    return eval_fn


def _resolve_eval_fn(
    *,
    rhs: NormalizedRhs,
    eval_fn: EvalFn | None,
    history_requirements: tuple[dict[str, object], ...],
) -> EvalFn:
    """Select vectorized, scalar, or history-sentinel eval_fn.

    Returns:
        Concrete evaluator callable to expose in :class:`CompiledRhs`.
    """
    if eval_fn is not None:
        return eval_fn
    if history_requirements:
        return _scalar_history_eval_unavailable()
    return _make_eval_fn(
        state_names=rhs.state_names,
        aliases=rhs.aliases,
        equations=rhs.equations,
        aliases_ir=rhs.aliases_ir,
        equations_ir=rhs.equations_ir,
    )


def _build_block_pytree_artifacts(
    *,
    rhs: NormalizedRhs,
    vec: Any,  # ruff: ignore[any-type]
    pytree_eval_fn: PytreeEvalFn | None,
    block_axes: tuple[BlockAxisInfo, ...],
    synth_consts: Mapping[str, object] | None,
) -> tuple[PytreeEvalFn | None, dict[str, tuple[int, ...]] | None]:
    """Build block-stripped pytree eval function and shapes when available.

    Returns:
        Tuple of ``(block_pytree_eval_fn, block_template_shapes)``.
    """
    block_pytree_eval_fn: PytreeEvalFn | None = None
    block_template_shapes: dict[str, tuple[int, ...]] | None = None
    if pytree_eval_fn is None or not block_axes:
        return block_pytree_eval_fn, block_template_shapes

    from op_system._normalize_block import strip_block_axis  # ruff: ignore[import-outside-top-level]

    stripped = strip_block_axis(rhs, block_axes[0].name)
    stripped_plan = vec.build_vector_plan(stripped)
    if stripped_plan is None:
        return block_pytree_eval_fn, block_template_shapes

    raw_block_fn: PytreeEvalFn = vec.make_pytree_eval_fn(stripped_plan)
    block_template_shapes = {
        tpl.base: tpl.shape for tpl in stripped_plan.state_templates
    }
    stripped_time_axis = str(stripped.meta.get("time_axis", "time"))
    stripped_axes_meta = tuple(stripped.meta.get("axes") or ())
    raw_block_fn = _wrap_pytree_eval_fn_for_time_varying(
        raw_block_fn,
        time_varying_params=stripped.time_varying_params,
        time_axis_name=stripped_time_axis,
        axes_meta=stripped_axes_meta,
        interpolation=str(stripped.meta.get("time_interpolation", "linear")),
    )
    if isinstance(synth_consts, _MappingABC) and synth_consts:
        raw_block_fn = _wrap_pytree_eval_fn_for_synth_consts(
            raw_block_fn, dict(synth_consts)
        )
    block_pytree_eval_fn = raw_block_fn
    return block_pytree_eval_fn, block_template_shapes


def compile_rhs(  # ruff: ignore[too-many-locals]
    rhs: NormalizedRhs,
    *,
    xp: object | None = None,
    detect_gauges: bool = False,
    gauge_fix: Mapping[str, float] | None = None,
) -> CompiledRhs:
    """Compile a normalized RHS into a runnable evaluation function.

    Always uses the vectorized eval path that operates on shaped buffers
    (one tensor expression per state template) for specs that declare axes.
    Specs without axes (genuinely scalar models) fall back to the scalar path.
    Raising :class:`UnsupportedFeatureError` if an axis-indexed spec cannot be
    vectorized, rather than silently falling back to the catastrophically slow
    scalar path.

    The returned ``eval_fn`` is **namespace-polymorphic**: it infers its
    array namespace from the input ``y`` at call time
    (through ``array_api_compat.array_namespace``), and returns arrays in that same
    namespace. Calling it with JAX arrays (or tracers) yields a JAX-native
    computation suitable for ``jax.jit`` / ``jax.vmap`` without any
    correctness wrapping.

    Args:
        rhs: Normalized RHS produced by `op_system.specs.normalize_rhs`.
        detect_gauges: Opt in to conservative structural scaling detection.
        gauge_fix: Positive scalar anchors for the reported scaling action.
        xp: **Deprecated.** Formerly the compile-time array namespace.
            Now ignored — the namespace is resolved per call
            from the input ``y``. Will be removed in a future release.

    Returns:
        A `CompiledRhs` containing an `eval_fn(t, y, **params) -> dydt`.
        For axis-indexed specs the returned object also carries
        ``pytree_eval_fn`` and ``template_shapes``.  If the spec declares
        axes but the vectorizer cannot build a plan an
        ``UnsupportedFeatureError`` is raised (see bail reason in the detail
        message) rather than silently degrading to the scalar path.
    """
    _warn_on_deprecated_xp(xp)
    _validate_rhs_type(rhs)

    _validate_history_kinds(
        _history_requirements_from_ir(
            aliases_ir=rhs.aliases_ir,
            equations_ir=rhs.equations_ir,
        )
        if _reduce_ir_has_history(rhs)
        else ()
    )

    vec, plan, eval_fn, pytree_eval_fn, template_shapes = _build_primary_eval_artifacts(
        rhs
    )

    # Apply both time-varying and synth-const wrappers to ``pytree_eval_fn``
    # BEFORE ``_build_history_artifacts`` consumes it.  history_eval_fn /
    # body_eval_fn capture the pytree_eval_fn reference at construction
    # time, so any later re-wrapping would not propagate into them; that
    # would leave runtime history-body calls missing time-varying param
    # slicing and synthesized constants (e.g. __op_system_mask__* one-hot
    # arrays for pinned transition selectors).
    synth_consts: Mapping[str, object] | None = None
    if eval_fn is not None:
        eval_fn, pytree_eval_fn = _wrap_time_varying_artifacts(
            rhs=rhs,
            eval_fn=eval_fn,
            pytree_eval_fn=pytree_eval_fn,
        )
        eval_fn, pytree_eval_fn, synth_consts = _apply_synth_const_wrappers(
            rhs=rhs,
            eval_fn=eval_fn,
            pytree_eval_fn=pytree_eval_fn,
        )

    history_requirements, history_eval_fn, body_eval_fn = _build_history_artifacts(
        rhs=rhs,
        plan=plan,
        pytree_eval_fn=pytree_eval_fn,
    )

    eval_fn = _resolve_eval_fn(
        rhs=rhs,
        eval_fn=eval_fn,
        history_requirements=history_requirements,
    )

    block_axes = analyze_block_axes(rhs)

    # ------------------------------------------------------------------
    # Block-stripped compile: produce a per-block-coord pytree_eval_fn by
    # stripping the first factorize axis from the RHS and re-running the
    # vectorizer.  Engines can jax.vmap this over the block axis instead
    # of baking literal axis indices that break under vmap.
    # ------------------------------------------------------------------
    block_pytree_eval_fn, block_template_shapes = _build_block_pytree_artifacts(
        rhs=rhs,
        vec=vec,
        pytree_eval_fn=pytree_eval_fn,
        block_axes=block_axes,
        synth_consts=synth_consts,
    )

    # Build per-block history / body eval fns when both the block compile and
    # history path succeeded.  These wrap ``block_pytree_eval_fn`` exactly as
    # ``history_eval_fn`` / ``body_eval_fn`` wrap ``pytree_eval_fn``.
    block_history_eval_fn, block_body_eval_fn = _build_block_history_artifacts(
        block_pytree_eval_fn=block_pytree_eval_fn,
        history_requirements=history_requirements,
    )

    reaction_artifacts = _build_reaction_artifacts(rhs=rhs, plan=plan, vec=vec)
    compiled = CompiledRhs(
        state_names=rhs.state_names,
        param_names=tuple(rhs.param_names),
        eval_fn=eval_fn,
        meta=rhs.meta,
        param_meta=MappingProxyType(
            dict(
                cast(
                    "Mapping[str, ParameterDeclaration]",
                    rhs.meta.get("parameter_declarations", {}),
                )
            )
        ),
        state_meta=MappingProxyType(
            dict(
                cast(
                    "Mapping[str, StateDeclaration]",
                    rhs.meta.get("state_declarations", {}),
                )
            )
        ),
        axis_meta=MappingProxyType(
            _axis_declarations(
                cast("Sequence[Mapping[str, object]]", rhs.meta.get("axes", ()))
            )
        ),
        operators=_parse_operator_descriptors(rhs.meta),
        observables=MappingProxyType(_compile_observables(rhs)),
        impulses=_compile_impulses(rhs),
        factorize_axes=_parse_factorize_axes(rhs.meta),
        block_axes=block_axes,
        pytree_eval_fn=pytree_eval_fn,
        template_shapes=template_shapes,
        block_pytree_eval_fn=block_pytree_eval_fn,
        block_template_shapes=block_template_shapes,
        history_requirements=history_requirements,
        history_eval_fn=history_eval_fn,
        body_eval_fn=body_eval_fn,
        block_history_eval_fn=block_history_eval_fn,
        block_body_eval_fn=block_body_eval_fn,
        reactions=reaction_artifacts.reactions,
        reaction_gaps=reaction_artifacts.gaps
        + (
            (ReactionGap("impulses", None, None, None, "scheduled_state_maps"),)
            if rhs.meta.get("op_system_impulses_ir")
            else ()
        ),
        _rhs=rhs,
    )

    return _gauge_options(compiled, detect=detect_gauges, anchors=gauge_fix)


def _gauge_options(
    compiled: CompiledRhs,
    *,
    detect: bool,
    anchors: Mapping[str, float] | None,
) -> CompiledRhs:
    """Restore or apply optional gauge compilation settings.

    Returns:
        Model with explicitly requested analysis/anchors, otherwise unchanged.

    Raises:
        TypeError: If options have invalid types.
    """
    if not isinstance(detect, bool) or (
        anchors is not None and not isinstance(anchors, _MappingABC)
    ):
        msg = "detect_gauges must be boolean and gauge_fix a parameter mapping"
        raise TypeError(msg)
    rhs = compiled._rhs  # ruff: ignore[private-member-access]
    assert rhs is not None  # ruff: ignore[assert]
    detect = detect or bool(rhs.meta.get("op_system_detect_gauges", False))
    if anchors is None:
        anchors = rhs.meta.get("op_system_gauge_fix")
    if (
        not detect
        and anchors is None
        and not rhs.meta.get("op_system_gauge_declarations")
    ):
        return compiled
    metadata = dict(rhs.meta)
    metadata["op_system_detect_gauges"] = detect
    if anchors is not None:
        metadata["op_system_gauge_fix"] = dict(anchors)
    compiled = replace(compiled, _rhs=replace(rhs, meta=metadata), meta=metadata)
    info = _analyze_gauges(compiled, detect=detect)
    compiled = replace(compiled, gauges=info)
    return _fix_gauge(compiled, info, anchors) if anchors is not None else compiled
