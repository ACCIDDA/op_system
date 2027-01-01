# flepimop2-op_system: Operator-Partitioned System Provider for flepimop2
# Copyright (C) 2026  Joshua Macdonald, Carl Pearson, Timothy Willard
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""flepimop2 System integration for op_system (minimal, single-file).

This module exposes a pydantic-powered System that compiles an op_system spec
once during validation and presents it as a flepimop2-compatible stepper.

flepimop2 resolves `module: op_system` to `flepimop2.system.op_system`; when a
pydantic BaseModel subclass is defined here, flepimop2 auto-generates a
`build()` function for config-driven construction.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import sys
import warnings
from collections.abc import Mapping, Sequence
from importlib import metadata
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    cast,
)

import numpy as np
from flepimop2.parameter.abc import ModelStateSpecification, ParameterRequest
from flepimop2.system.abc import SystemABC
from flepimop2.typing import (
    IdentifierString,
    RaiseOnMissing,
    StateChangeEnum,
    SystemProtocol,
)

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override
from pydantic import ConfigDict, Field, PrivateAttr

from op_system import CompiledImpulse, CompiledReaction, CompiledRhs, compile_spec

from ._configuration_axes import (
    configured_axes,
    undeclared_axes,
)

_DISTRIBUTION_NAME = "flepimop2-op-system"
_UNKNOWN_VERSION = "0+unknown"


def _distribution_version() -> str:
    """Return installed metadata or a source-tree fallback version."""
    try:
        return metadata.version(_DISTRIBUTION_NAME)
    except metadata.PackageNotFoundError:
        return _UNKNOWN_VERSION


__version__ = _distribution_version()

if TYPE_CHECKING:
    from collections.abc import Callable

    from flepimop2.axis import AxisCollection
    from flepimop2.typing import Array

    from op_system import HistoryProvider
    from op_system._operators import OperatorDescriptor
    from op_system.compile import ReactionPropensityFn


_SPEC_ERRORS = (ValueError, NotImplementedError)


class _AxesMeta(NamedTuple):
    axis_order: tuple[str, ...]
    axis_sizes: dict[str, int]
    axis_coords: dict[str, np.ndarray]
    axis_types: dict[str, str]


def _warn_if_moved(where: str, coords: np.ndarray, points: Sequence[float]) -> None:
    """Warn if the points of a continuous axis are not at the coordinates.

    A thousandth of the distance to the nearest coordinate is allowed for rounding.
    """
    distance = np.abs(coords - np.asarray(points))
    gaps = np.abs(np.diff(coords)) if coords.size > 1 else np.ones(1)
    nearest = np.minimum(np.append(gaps, gaps[-1]), np.insert(gaps, 0, gaps[0]))
    if np.all(distance <= 1e-3 * nearest):
        return
    worst = int(np.argmax(distance - 1e-3 * nearest))
    warnings.warn(
        f"{where} have different coordinates, for example {coords[worst]:.10g} and "
        f"{points[worst]:.10g} at position {worst}. A parameter that depends on the "
        "coordinate is evaluated at the second, the midpoint of a bin. Change the "
        "domain, or use labels in the configuration if parameters are given as arrays. "
        "A later release will raise an error.",
        FutureWarning,
        stacklevel=4,
    )


def _numbers(labels: tuple[object, ...]) -> np.ndarray | None:
    """Return the coordinates of an axis, or None if its labels are not numbers."""
    try:
        return np.asarray(labels, dtype=float)
    except ValueError:
        return None


class OpSystemSystem(SystemABC, module="flepimop2.system.op_system"):  # ruff: ignore[undocumented-public-class]
    state_change: StateChangeEnum = StateChangeEnum.FLOW

    spec: dict[str, object] = Field(
        default=..., description="Inline op_system RHS specification (already loaded)"
    )

    model_config = ConfigDict(extra="allow")

    _own_options: dict[str, Any] | None = PrivateAttr(default=None)
    _undeclared: frozenset[str] = PrivateAttr(default=frozenset())
    _added_axes: list[dict[str, object]] = PrivateAttr(default_factory=list)
    _pending: Exception | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:  # ruff: ignore[any-type]
        """Compile `op_system` specification and prepare stepper and shape helpers.

        The compiled ``eval_fn`` is **namespace-polymorphic**: it infers
        its array namespace from the input ``state`` at call time via
        ``array_api_compat.array_namespace``. Callers select the array
        namespace (NumPy, JAX, Torch) through runtime state arrays. The
        system provider and numerical engine are separate framework modules;
        provider configuration performs no array namespace coercion.

        A specification that uses an axis without declaring it is compiled again in
        `model_state` or `requested_parameters`, which receive the axes of the
        configuration. An error at construction is then kept until that call.
        """
        del context
        self._own_options = self.options
        self._undeclared = undeclared_axes(self.spec)
        try:
            self._compile(self.spec)
        except _SPEC_ERRORS as error:
            if not self._undeclared:
                raise
            self._pending = error

    def _add_configured_axes(self, axes: AxisCollection) -> None:
        """Compile with the axes that only the configuration declares.

        Raises:
            ValueError: If the specification still has no valid meaning.
        """
        added = configured_axes(self._undeclared, axes)
        if added and added != self._added_axes:
            declared = cast("list[object]", self.spec.get("axes") or [])
            self._compile({**self.spec, "axes": [*declared, *added]})
            self._added_axes = added
            self._pending = None
        elif self._pending is not None:
            raise ValueError(self._pending_message()) from self._pending

    def _pending_message(self) -> str:
        names = ", ".join(sorted(self._undeclared))
        return (
            f"{self._pending} The spec uses axes that it does not declare: "
            f"{names}. Declare them in the spec, or under 'axes' in the flepimop2 "
            "configuration, which the system receives in requested_parameters(axes)."
        )

    @override
    def option(self, name: str, default: Any = RaiseOnMissing) -> Any:
        """Return an option of the compiled model.

        Raises:
            ValueError: If the model still needs axes from the configuration.
        """
        if self._pending is not None:
            raise ValueError(self._pending_message()) from self._pending
        return super().option(name, default)

    def _compile(self, spec: Mapping[str, object]) -> None:
        """Compile a complete specification and expose the result as options."""
        compiled = compile_spec(spec)
        axes_meta = self._extract_axes_meta(compiled)
        mixing_kernels = self._build_mixing_kernels(compiled, axes_meta.axis_coords)
        shape_dims, flatten_fn, unflatten_fn = self._make_shape_helpers(
            len(compiled.state_names),
            axes_meta,
            excluded_axes=tuple(compiled.meta.get("op_system_sparse_edge_axes", ())),
        )

        self.options = self._build_options(
            compiled=compiled,
            axes_meta=axes_meta,
            shape_helpers=(shape_dims, flatten_fn, unflatten_fn),
            mixing_kernels=mixing_kernels,
        )

        if compiled.impulses:
            self.options["impulse_rhs"] = self._make_stepper(
                compiled=compiled, mixing_kernels=mixing_kernels, allow_impulses=True
            )
            self.options["impulses"] = self._make_impulse_steppers(
                compiled=compiled, mixing_kernels=mixing_kernels
            )

        self._stepper = self._make_stepper(
            compiled=compiled, mixing_kernels=mixing_kernels
        )

        self._stepper_pytree = self._maybe_make_pytree_stepper(
            compiled=compiled,
            mixing_kernels=mixing_kernels,
        )
        self.options["pytree_stepper_fn"] = self._stepper_pytree

        self._stepper_block_pytree = self._maybe_make_block_pytree_stepper(
            compiled=compiled,
            mixing_kernels=mixing_kernels,
        )
        self.options["block_pytree_stepper_fn"] = self._stepper_block_pytree

        self._stepper_history = self._maybe_make_history_stepper(
            compiled=compiled,
            mixing_kernels=mixing_kernels,
        )
        self.options["history_stepper_fn"] = self._stepper_history

        self._stepper_body_eval = self._maybe_make_body_eval(
            compiled=compiled,
            mixing_kernels=mixing_kernels,
        )
        self.options["body_eval_fn"] = self._stepper_body_eval

        self._compiled_rhs = compiled  # handy for debugging/adapters
        self._stepper_block_history = self._maybe_make_block_history_stepper(
            compiled=compiled,
            mixing_kernels=mixing_kernels,
        )
        self.options["block_history_stepper_fn"] = self._stepper_block_history

        self._stepper_block_body_eval = self._maybe_make_block_body_eval(
            compiled=compiled,
            mixing_kernels=mixing_kernels,
        )
        self.options["block_body_eval_fn"] = self._stepper_block_body_eval

        self.options["reactions"] = self._make_reaction_steppers(
            compiled=compiled,
            mixing_kernels=mixing_kernels,
        )
        if compiled.impulses:
            self._stepper_pytree = None
            self._stepper_block_pytree = None
            self._stepper_history = None
            self._stepper_body_eval = None
            self._stepper_block_history = None
            self._stepper_block_body_eval = None
            for option in (
                "pytree_stepper_fn",
                "block_pytree_stepper_fn",
                "history_stepper_fn",
                "body_eval_fn",
                "block_history_stepper_fn",
                "block_body_eval_fn",
            ):
                self.options[option] = None

    @staticmethod
    def _extract_axis_labels(compiled: CompiledRhs) -> dict[str, tuple[str, ...]]:
        """Preserve declared axis coordinate labels for shaped-IC resolution.

        Returns:
            Mapping from axis name to declared coordinate labels.
        """
        axis_labels: dict[str, tuple[str, ...]] = {}
        for ax in compiled.meta.get("axes", []) or []:
            name = ax.get("name")
            coords = ax.get("coords")
            if isinstance(name, str) and isinstance(coords, (list, tuple)):
                axis_labels[name] = tuple(str(c) for c in coords)
        return axis_labels

    @staticmethod
    def _merged_params(
        mixing_kernels: Mapping[str, np.ndarray],
        kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Merge static mixing-kernel params with call-time kwargs.

        Returns:
            Dict containing kernel defaults overridden by runtime kwargs.
        """
        merged = dict(mixing_kernels)
        merged.update(kwargs)
        return merged

    def _build_options(
        self,
        *,
        compiled: CompiledRhs,
        axes_meta: _AxesMeta,
        shape_helpers: tuple[
            tuple[int, ...],
            Callable[[np.ndarray], np.ndarray],
            Callable[[np.ndarray], np.ndarray],
        ],
        mixing_kernels: Mapping[str, np.ndarray],
    ) -> dict[str, object]:
        """Build the public options map surfaced to engine plugins.

        Returns:
            Fully-populated options mapping for bound steppers/plugins.
        """
        shape_dims, flatten_fn, unflatten_fn = shape_helpers
        return {
            **dict(self._own_options or {}),
            "axis_order": axes_meta.axis_order,
            "axis_sizes": axes_meta.axis_sizes,
            "axis_coords": axes_meta.axis_coords,
            "axis_types": axes_meta.axis_types,
            "axis_labels": self._extract_axis_labels(compiled),
            "time_axis": compiled.meta.get("time_axis", "time"),
            "time_interpolation": compiled.meta.get("time_interpolation", "linear"),
            "time_coordinates": compiled.meta.get("time_coordinates", ()),
            "forcing_breakpoints": compiled.meta.get("forcing_breakpoints", ()),
            "impulse_times": compiled.impulse_times,
            "impulses": (),
            "state_names": compiled.state_names,
            "initial_state": compiled.meta.get("initial_state"),
            "state_shape": shape_dims,
            "flatten": flatten_fn,
            "unflatten": unflatten_fn,
            "mixing_kernels": dict(mixing_kernels),
            "operators": self._extract_operators(compiled),
            "operator_axis": self._extract_operator_axis(compiled),
            "factorize_axes": compiled.factorize_axes,
            "block_axes": compiled.block_axes,
            "template_shapes": compiled.template_shapes,
            "block_template_shapes": compiled.block_template_shapes,
            "pytree_stepper_fn": None,
            "block_pytree_stepper_fn": None,
            "history_requirements": compiled.history_requirements,
            "history_stepper_fn": None,
            "body_eval_fn": None,
            "block_history_stepper_fn": None,
            "block_body_eval_fn": None,
            "reactions": (),
            "reaction_gaps": compiled.reaction_gaps,
        }

    @staticmethod
    def _make_stepper(
        *,
        compiled: CompiledRhs,
        mixing_kernels: Mapping[str, np.ndarray],
        allow_impulses: bool = False,
    ) -> Callable[[np.float64, Array], Array]:
        """Build scalar-vector stepper wrapper around compiled.eval_fn.

        Returns:
            Callable matching the flat state-vector stepper contract.
        """
        n_state = len(compiled.state_names)

        def _stepper(
            time: np.float64,
            state: Array,
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> Array:
            if compiled.impulses and not allow_impulses:
                msg = (
                    "This model declares impulses; an impulse-aware engine must "
                    "validate the schedule and use option('impulse_rhs')."
                )
                raise NotImplementedError(msg)
            shape = getattr(state, "shape", None)
            if shape != (n_state,):
                msg = (
                    "state must be a 1D array matching the spec state length; "
                    f"expected ({n_state},), got {shape}."
                )
                raise ValueError(msg)
            params = OpSystemSystem._merged_params(mixing_kernels, kwargs)
            return compiled.eval_fn(time, state, **params)

        return _stepper

    @staticmethod
    def _make_impulse_steppers(
        *, compiled: CompiledRhs, mixing_kernels: Mapping[str, np.ndarray]
    ) -> tuple[CompiledImpulse, ...]:
        """Forward recorded maps with the same static parameter binding as the RHS.

        Returns:
            Immutable records with kernel-aware flat maps.
        """

        def wrap(event: CompiledImpulse) -> CompiledImpulse:
            def evaluate(t: object, y: object, **params: object) -> object:
                return event.eval_fn(
                    t, y, **OpSystemSystem._merged_params(mixing_kernels, params)
                )

            return event._replace(eval_fn=evaluate)

        return tuple(wrap(event) for event in compiled.impulses)

    @staticmethod
    def _make_reaction_steppers(
        *,
        compiled: CompiledRhs,
        mixing_kernels: Mapping[str, np.ndarray],
    ) -> tuple[CompiledReaction, ...]:
        """Wrap each compiled reaction's propensity_fn with kernel-merged params.

        Mirrors ``_maybe_make_pytree_stepper``'s ``mixing_kernels`` merging so
        a reaction's rate expression can reference kernel-derived values the
        same way the main RHS can. ``compiled.reactions`` is empty for
        ``kind: expr`` specs and for transitions specs with no in-scope named
        transitions (see ``op_system._reactions``), in which case this
        returns ``()``.

        Returns:
            One kernel-merged-params ``CompiledReaction`` per entry in
            ``compiled.reactions``, same order, same metadata -- only
            ``propensity_fn`` differs.
        """

        def _merge_callback(fn: ReactionPropensityFn) -> ReactionPropensityFn:
            def merged(t: object, y: dict[str, Any], **params: object) -> object:
                return fn(t, y, **OpSystemSystem._merged_params(mixing_kernels, params))

            return merged

        def _wrap(reaction: CompiledReaction) -> CompiledReaction:
            resolved = reaction.resolved_propensity_fn
            return dataclasses.replace(
                reaction,
                propensity_fn=_merge_callback(reaction.propensity_fn),
                resolved_propensity_fn=(
                    _merge_callback(resolved) if resolved is not None else None
                ),
            )

        return tuple(_wrap(r) for r in compiled.reactions)

    @staticmethod
    def _maybe_make_pytree_stepper(
        *,
        compiled: CompiledRhs,
        mixing_kernels: Mapping[str, np.ndarray],
    ) -> Callable[[np.float64, dict[str, Any]], dict[str, Any]] | None:
        """Build optional PyTree stepper wrapper when vectorized path exists.

        Returns:
            PyTree stepper callable when available, otherwise ``None``.
        """
        pytree_eval_fn = compiled.pytree_eval_fn
        if pytree_eval_fn is None:
            return None

        def _stepper_pytree(
            time: np.float64,
            state_dict: dict[str, Any],
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> dict[str, Any]:
            params = OpSystemSystem._merged_params(mixing_kernels, kwargs)
            return pytree_eval_fn(time, state_dict, **params)

        return _stepper_pytree

    @staticmethod
    def _maybe_make_block_pytree_stepper(
        *,
        compiled: CompiledRhs,
        mixing_kernels: Mapping[str, np.ndarray],
    ) -> Callable[[np.float64, dict[str, Any]], dict[str, Any]] | None:
        """Build optional block-pytree stepper wrapper.

        Returns:
            Block-pytree stepper callable when available, otherwise ``None``.
        """
        block_pytree_eval_fn = compiled.block_pytree_eval_fn
        if block_pytree_eval_fn is None:
            return None

        def _stepper_block_pytree(
            time: np.float64,
            state_dict: dict[str, Any],
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> dict[str, Any]:
            params = OpSystemSystem._merged_params(mixing_kernels, kwargs)
            return block_pytree_eval_fn(time, state_dict, **params)

        return _stepper_block_pytree

    @staticmethod
    def _maybe_make_history_stepper(
        *,
        compiled: CompiledRhs,
        mixing_kernels: Mapping[str, np.ndarray],
    ) -> Callable[..., dict[str, Any]] | None:
        """Build optional history-provider-aware stepper wrapper.

        Returns:
            History-aware stepper callable when available, otherwise ``None``.
        """
        history_eval_fn = compiled.history_eval_fn
        if history_eval_fn is None:
            return None

        def _stepper_history(
            time: np.float64,
            state_dict: dict[str, Any],
            *,
            history_provider: HistoryProvider,
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> dict[str, Any]:
            params = OpSystemSystem._merged_params(mixing_kernels, kwargs)
            return history_eval_fn(
                time,
                state_dict,
                history_provider=history_provider,
                **params,
            )

        return _stepper_history

    @staticmethod
    def _maybe_make_body_eval(
        *,
        compiled: CompiledRhs,
        mixing_kernels: Mapping[str, np.ndarray],
    ) -> Callable[..., dict[int, object]] | None:
        """Build optional body-eval wrapper for history engines.

        Returns:
            Body-eval callable when available, otherwise ``None``.
        """
        body_eval_fn = compiled.body_eval_fn
        if body_eval_fn is None:
            return None

        def _stepper_body_eval(
            time: np.float64,
            state_dict: dict[str, Any],
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> dict[int, object]:
            params = OpSystemSystem._merged_params(mixing_kernels, kwargs)
            return body_eval_fn(time, state_dict, **params)

        return _stepper_body_eval

    @staticmethod
    def _maybe_make_block_history_stepper(
        *,
        compiled: CompiledRhs,
        mixing_kernels: Mapping[str, np.ndarray],
    ) -> Callable[..., dict[str, Any]] | None:
        """Build optional per-block history-provider-aware stepper wrapper.

        Returns:
            Block-history stepper callable when available, otherwise ``None``.
        """
        block_history_eval_fn = compiled.block_history_eval_fn
        if block_history_eval_fn is None:
            return None

        def _stepper_block_history(
            time: np.float64,
            state_dict: dict[str, Any],
            *,
            history_provider: HistoryProvider,
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> dict[str, Any]:
            params = OpSystemSystem._merged_params(mixing_kernels, kwargs)
            return block_history_eval_fn(
                time,
                state_dict,
                history_provider=history_provider,
                **params,
            )

        return _stepper_block_history

    @staticmethod
    def _maybe_make_block_body_eval(
        *,
        compiled: CompiledRhs,
        mixing_kernels: Mapping[str, np.ndarray],
    ) -> Callable[..., dict[int, object]] | None:
        """Build optional per-block body-eval wrapper for history engines.

        Returns:
            Block-body-eval callable when available, otherwise ``None``.
        """
        block_body_eval_fn = compiled.block_body_eval_fn
        if block_body_eval_fn is None:
            return None

        def _stepper_block_body_eval(
            time: np.float64,
            state_dict: dict[str, Any],
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> dict[int, object]:
            params = OpSystemSystem._merged_params(mixing_kernels, kwargs)
            return block_body_eval_fn(time, state_dict, **params)

        return _stepper_block_body_eval

    @override
    def _bind_impl(
        self, params: dict[IdentifierString, Any] | None = None
    ) -> SystemProtocol:
        """Return a stepper with any static parameters partially applied.

        The returned callable additionally exposes ``option(name, default=...)``
        so that engine plugins (notably the diffrax wrapper engine) can read
        compiled metadata — ``state_names``, ``initial_state`` map, axis
        order/coords/sizes, declared operators, etc. — from the bound
        stepper.  This bridges the WrapperEngine contract (which only forwards
        the bound callable, not the System object) with op_system's need to
        publish per-spec layout information to its consumers.

        Raises:
            ValueError: If the model still needs axes from the configuration.
        """
        if self._pending is not None:
            raise ValueError(self._pending_message()) from self._pending
        bound = functools.partial(self._stepper, **(params or {}))
        bound.option = self.option  # type: ignore[attr-defined]
        if self._stepper_pytree is not None:
            bound.pytree_stepper = functools.partial(  # type: ignore[attr-defined]
                self._stepper_pytree, **(params or {})
            )
        if self._stepper_history is not None:
            # ``history_provider`` is per-call (not partialized) because the
            # engine constructs and owns the history buffer registry.
            bound.history_stepper = functools.partial(  # type: ignore[attr-defined]
                self._stepper_history, **(params or {})
            )
        if self._stepper_body_eval is not None:
            bound.body_eval = functools.partial(  # type: ignore[attr-defined]
                self._stepper_body_eval, **(params or {})
            )
        return cast("SystemProtocol", bound)

    @override
    def requested_parameters(  # ruff: ignore[complex-structure, too-many-branches]
        self,
        axes: AxisCollection,
    ) -> dict[IdentifierString, ParameterRequest]:
        """Declare the parameters consumed by the compiled RHS.

        Returns:
            Mapping of parameter name to a `ParameterRequest`. Names that
            appear as shaped-parameter references (``theta[imm]``) in the
            spec are requested as shaped (one ndarray); time-varying
            parameters (e.g. ``beta[time, age]``) are requested with their
            full axes including the configured time axis.

        Raises:
            ValueError: If an axis of a parameter has another size or other labels
                than in the specification, if an `initial_state` entry has an
                unexpected type, or a shaped IC entry collides with an existing
                request that declares a different axis tuple for the same parameter
                name.

        Notes:
            Initial-state seed names (referenced from `meta['initial_state']`
            but not necessarily from any rate expression) are also requested
            so engine plugins can assemble the state vector from `params`.
            Literal numeric entries (``C[loc]: 0.0``) are constants and
            request nothing.
            Mixing-kernel names are computed internally and excluded.
            A continuous axis with other coordinates than in the specification gives
            a ``FutureWarning`` if a parameter has this axis.
        """
        self._add_configured_axes(axes)
        requests: dict[IdentifierString, ParameterRequest] = {}
        mixing_kernel_names = set((self.options or {}).get("mixing_kernels", {}).keys())
        # Names provided by the compiled-RHS runtime environment, not by config
        # (numpy/jax namespace, simulation time, and built-in summation helpers).
        builtin_names = {"np", "t", "sum_state", "sum_prefix"}
        # Normalize-time synthesized constants (e.g. one-hot masks for pinned
        # transition selectors) are injected into ``params`` by ``compile_rhs``
        # and must not be requested from configuration.
        synth_const_names = set(
            (self._compiled_rhs.meta.get("op_system_synth_constants") or {}).keys()
        )

        # Non-time-varying shaped parameters first.  ``shaped_params`` in
        # meta carries reduced (non-time) axes for tv params, but tv names
        # are emitted separately below with their full axes; skip them here.
        shaped_meta = self._compiled_rhs.meta.get("shaped_params") or ()
        time_varying_meta = self._compiled_rhs.meta.get("time_varying_params") or ()
        time_varying_names = {name for name, _ in time_varying_meta}
        for shaped_name, shaped_axes in shaped_meta:
            if shaped_name in mixing_kernel_names or shaped_name in builtin_names:
                continue
            if shaped_name in synth_const_names:
                continue
            if shaped_name in time_varying_names:
                continue
            requests[shaped_name] = ParameterRequest(
                name=shaped_name, axes=tuple(shaped_axes)
            )

        # Time-varying parameters: a single ParameterRequest per name with
        # the full axes tuple (including the configured time axis).  At
        # call time the compiled wrapper interpolates along the time axis
        # using the time axis's declared ``coords`` as the grid, so the
        # supplied array must be shaped exactly as declared in the spec.
        for tv_name, tv_axes in time_varying_meta:
            if tv_name in mixing_kernel_names or tv_name in builtin_names:
                continue
            requests[tv_name] = ParameterRequest(name=tv_name, axes=tuple(tv_axes))

        for name in self._compiled_rhs.param_names:
            if (
                name in mixing_kernel_names
                or name in builtin_names
                or name in synth_const_names
                or name in requests
            ):
                continue
            requests[name] = ParameterRequest(name=name)
        for event in self._compiled_rhs.impulses:
            for name, parameter_axes in event.parameter_axes:
                if name not in mixing_kernel_names:
                    requests[name] = ParameterRequest(name=name, axes=parameter_axes)
        init_map = (self.options or {}).get("initial_state") or {}
        for entry in init_map.values():
            if isinstance(entry, float):
                # Literal IC entry: a constant the engine uses directly, so no
                # seed parameter is requested.
                continue
            if isinstance(entry, str):
                # Scalar IC entry: a single shared parameter.
                if entry in requests:
                    continue
                requests[entry] = ParameterRequest(name=entry)
            elif isinstance(entry, Mapping) and "shaped" in entry:
                # Shaped IC entry: one ParameterRequest per (name, axes)
                # tuple, requested with the declared shape so the engine
                # can index into it per state cell using `entry["coords"]`.
                shaped_name = entry["shaped"]
                shaped_axes = tuple(entry.get("axes", ()))
                existing = requests.get(shaped_name)
                if existing is not None:
                    if tuple(existing.axes) != shaped_axes:
                        msg = (
                            f"initial_state shaped entry for "
                            f"{shaped_name!r} declares axes "
                            f"{shaped_axes!r} but the same name was "
                            f"already requested with axes "
                            f"{tuple(existing.axes)!r}"
                        )
                        raise ValueError(msg)
                    continue
                requests[shaped_name] = ParameterRequest(
                    name=shaped_name, axes=shaped_axes
                )
            else:
                msg = (
                    f"initial_state entry has unexpected type "
                    f"{type(entry).__name__!r}; expected a parameter name "
                    "string, a shaped-entry mapping or a literal number"
                )
                raise ValueError(msg)
        # Operator velocity/rate fields are consumed by engine plugins (not by
        # the compiled rhs eval_fn), but still need to be in the params dict.
        for op in self._compiled_rhs.operators:
            self._collect_operator_param_requests(op, requests)
        self._compare_axes(
            axes, {name for request in requests.values() for name in request.axes}
        )
        return requests

    def _compare_axes(self, axes: AxisCollection, used: set[str]) -> None:
        """Compare the axes of the specification with those of the configuration.

        Only the axes of a requested parameter are compared. The configuration may
        declare others for another system. flepimop2 reports a missing axis when it
        builds the parameter.

        Raises:
            ValueError: If the size, the labels or their order differ.
        """
        meta = self._compiled_rhs.meta
        generated = meta.get("op_system_sparse_edge_axes", ())
        for declared in meta.get("axes") or ():
            name = str(declared["name"])
            given = axes.get(name)
            coords = tuple(declared.get("coords") or ())
            if name not in used or given is None or not coords:
                continue
            where = f"axis {name!r} of the op_system spec and of the configuration"
            if given.size != len(coords):
                msg = f"{where} have different sizes: {len(coords)} and {given.size}"
                raise ValueError(msg)
            if given.labels is not None:
                if declared.get("type") == "continuous" or name in generated:
                    continue
                for own, other in zip(map(str, coords), given.labels, strict=True):
                    if own != other.strip():
                        msg = f"{where} have different labels: {own!r} and {other!r}"
                        raise ValueError(msg)
            elif given.domain is not None and given.spacing is not None:
                numbers = _numbers(coords)
                if numbers is not None:
                    _warn_if_moved(where, numbers, given.points())

    @staticmethod
    def _collect_operator_param_requests(
        op: OperatorDescriptor,
        requests: dict[IdentifierString, ParameterRequest],
    ) -> None:
        """Add velocity/rate/kernel-param names referenced by `op` to `requests`.

        Kernel parameters listed in ``kernel.param_axes`` are requested with
        the declared axes; all other operator parameters are scalar requests.

        Raises:
            TypeError: If ``kernel.param_axes`` is not a mapping of parameter
                names to lists of axis names.
        """
        for value in (op.velocity, op.rate):
            if (
                isinstance(value, str)
                and value.isidentifier()
                and value != "t"
                and value not in requests
            ):
                requests[value] = ParameterRequest(name=value)
        if op.kernel is None:
            return
        kernel_params = op.kernel.get("params")
        if not isinstance(kernel_params, Mapping):
            return
        # Operators whose parameters are arrays (e.g. an ``[imm, imm]`` matrix
        # or a ``[time]`` series) declare their axes in ``kernel.param_axes``
        # keyed by parameter name; undeclared names stay scalar requests.
        param_axes = op.kernel.get("param_axes") or {}
        if not isinstance(param_axes, Mapping):
            msg = "operator kernel.param_axes must map parameter names to axis lists"
            raise TypeError(msg)
        for value in kernel_params.values():
            if (
                isinstance(value, str)
                and value.isidentifier()
                and value not in requests
            ):
                axes = param_axes.get(value, ())
                if isinstance(axes, str) or not all(isinstance(a, str) for a in axes):
                    msg = f"kernel.param_axes[{value!r}] must be a list of axis names"
                    raise TypeError(msg)
                requests[value] = ParameterRequest(name=value, axes=tuple(axes))

    @override
    def model_state(
        self,
        axes: AxisCollection,
    ) -> ModelStateSpecification | None:
        """Declare an empty model-state specification.

        Returns:
            An empty `ModelStateSpecification`.

        Notes:
            op_system's compartment vector is not assembled by flepimop2 from
            `ModelStateSpecification.parameter_names` because seed parameters
            are reused across many state cells (e.g. one ``zero_init`` for
            every empty compartment), which `ModelStateSpecification` forbids
            (`parameter_names must be unique`).  Engine plugins instead
            consume ``system.options['initial_state']`` (a
            ``state_name -> param_name`` map) together with the resolved
            ``params`` dict to build the state vector themselves.  Returning
            an empty specification here just keeps the simulator's resolve
            path satisfied without claiming an assembly contract op_system
            does not own.
        """
        self._add_configured_axes(axes)
        return ModelStateSpecification(parameter_names=())

    @staticmethod
    def _extract_axes_meta(compiled: CompiledRhs) -> _AxesMeta:
        axes_meta = compiled.meta.get("axes", [])
        axis_sizes: dict[str, int] = {"subgroup": 1}
        axis_coords: dict[str, np.ndarray] = {
            "subgroup": np.asarray([0], dtype=np.float64)
        }
        axis_types: dict[str, str] = {"subgroup": "categorical"}
        axis_order: list[str] = ["state", "subgroup"]
        for ax in axes_meta:
            name = str(ax.get("name"))
            size = int(ax.get("size", 0) or len(ax.get("coords", []) or []))
            raw_coords = ax.get("coords", None)
            try:
                coords = (
                    np.asarray(raw_coords, dtype=np.float64)
                    if raw_coords is not None
                    else np.arange(size, dtype=np.float64)
                )
            except (ValueError, TypeError):
                coords = np.arange(size, dtype=np.float64)
            axis_sizes[name] = size
            axis_coords[name] = coords
            axis_types[name] = str(ax.get("type", "categorical"))
            axis_order.append(name)
        return _AxesMeta(
            axis_order=tuple(axis_order),
            axis_sizes=axis_sizes,
            axis_coords=axis_coords,
            axis_types=axis_types,
        )

    @staticmethod
    def _extract_operators(
        compiled: CompiledRhs,
    ) -> tuple[OperatorDescriptor, ...]:
        """Return the typed operator descriptors from the compiled spec.

        Returns:
            Tuple of :class:`OperatorDescriptor` instances (empty if none declared).
        """
        return compiled.operators

    @staticmethod
    def _extract_operator_axis(compiled: CompiledRhs) -> str | None:
        """Return the single shared axis name if all operators act on the same axis.

        Returns:
            Shared axis name, or ``None`` if there are zero or multiple axes.
        """
        if not compiled.operators:
            return None
        axes = {op.axis for op in compiled.operators}
        if len(axes) == 1:
            return next(iter(axes))
        return None

    def _build_mixing_kernels(
        self, compiled: CompiledRhs, axis_coords: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        mixing_meta = compiled.meta.get("kernels", []) or []
        kernels: dict[str, np.ndarray] = {}
        for mk in mixing_meta:
            name = str(mk.get("name"))
            if not name or name in kernels:
                continue
            value = mk.get("value")
            axes = tuple(mk.get("axes", ()))
            form = str(mk.get("form", "custom_value"))
            params = mk.get("params") or {}
            if value is not None:
                kernels[name] = np.asarray(value, dtype=np.float64)
                continue
            kernels[name] = self._generate_kernel(form, params, axes, axis_coords)
        return kernels

    @staticmethod
    def _as_float(val: object) -> float:
        return float(val)  # type: ignore[arg-type]

    @staticmethod
    def _generate_kernel(
        form: str,
        params: dict[str, object],
        axes: tuple[str, ...],
        axis_coords: dict[str, np.ndarray],
    ) -> np.ndarray:
        def _axis_coords(ax_name: str) -> np.ndarray:
            if ax_name not in axis_coords:
                msg = f"mixing references unknown axis {ax_name!r}"
                raise ValueError(msg)
            return np.asarray(axis_coords[ax_name], dtype=np.float64)

        if not axes:
            return np.asarray(params.get("value", 0.0), dtype=np.float64)
        coords0 = _axis_coords(axes[0])
        coords1 = _axis_coords(axes[1]) if len(axes) > 1 else coords0
        dx = np.abs(coords0[:, None] - coords1[None, :])
        form_l = form.lower()
        scale = OpSystemSystem._as_float(params.get("scale", 1.0))
        if form_l == "custom_value":
            val = params.get("value")
            if val is None:
                message = "custom_value mixing requires params.value"
                raise ValueError(message)
            return np.asarray(val, dtype=np.float64)
        handlers = {
            "erfc": OpSystemSystem._kernel_erfc,
            "gaussian": OpSystemSystem._kernel_gaussian,
            "exponential": OpSystemSystem._kernel_exponential,
            "gamma": OpSystemSystem._kernel_gamma,
            "power_law": OpSystemSystem._kernel_power_law,
        }
        if form_l not in handlers:
            msg = f"Unsupported mixing form {form}"
            raise ValueError(msg)
        kernel_fn = handlers[form_l]
        return kernel_fn(dx, params, scale)

    @staticmethod
    def _kernel_erfc(
        dx: np.ndarray, params: dict[str, object], scale: float
    ) -> np.ndarray:
        sigma = OpSystemSystem._as_float(params.get("sigma", 1.0))
        # Kernel construction is a one-time host operation. Use erfc directly
        # to retain positive tails that would round to zero in 1 - erf(x).
        values = np.fromiter(
            (math.erfc(float(value)) for value in (dx / sigma).flat),
            dtype=np.float64,
            count=dx.size,
        )
        return scale * values.reshape(dx.shape)

    @staticmethod
    def _kernel_gaussian(
        dx: np.ndarray, params: dict[str, object], scale: float
    ) -> np.ndarray:
        sigma = OpSystemSystem._as_float(params.get("sigma", 1.0))
        denom = 2.0 * sigma * sigma
        result = scale * np.exp(-(dx**2) / denom)
        return np.asarray(result, dtype=np.float64)

    @staticmethod
    def _kernel_exponential(
        dx: np.ndarray, params: dict[str, object], scale: float
    ) -> np.ndarray:
        lambda_param = OpSystemSystem._as_float(params.get("lambda", 1.0))
        result = scale * np.exp(-dx / lambda_param)
        return np.asarray(result, dtype=np.float64)

    @staticmethod
    def _kernel_gamma(
        dx: np.ndarray, params: dict[str, object], scale: float
    ) -> np.ndarray:
        k_param = OpSystemSystem._as_float(params.get("k", 1.0))
        theta = OpSystemSystem._as_float(params.get("theta", 1.0))
        dx_safe = np.clip(dx, 1e-12, None)
        result = scale * (dx_safe / theta) ** (k_param - 1.0) * np.exp(-dx_safe / theta)
        return np.asarray(result, dtype=np.float64)

    @staticmethod
    def _kernel_power_law(
        dx: np.ndarray, params: dict[str, object], scale: float
    ) -> np.ndarray:
        sigma = OpSystemSystem._as_float(params.get("sigma", 1.0))
        p_param = OpSystemSystem._as_float(params.get("p", 1.0))
        result = scale * (1.0 + dx / sigma) ** (-p_param)
        return np.asarray(result, dtype=np.float64)

    @staticmethod
    def _make_shape_helpers(
        n_state: int,
        axes_meta: _AxesMeta,
        *,
        excluded_axes: tuple[str, ...] = (),
    ) -> tuple[
        tuple[int, ...],
        Callable[[np.ndarray], np.ndarray],
        Callable[[np.ndarray], np.ndarray],
    ]:
        shape_dims = (
            n_state,
            axes_meta.axis_sizes.get("subgroup", 1),
            *[
                axes_meta.axis_sizes[a]
                for a in axes_meta.axis_order
                if a not in {"state", "subgroup", *excluded_axes}
            ],
        )

        def _flatten(state_tensor: np.ndarray) -> np.ndarray:
            arr = np.asarray(state_tensor, dtype=np.float64)
            return arr.reshape(-1)

        def _unflatten(state_flat: np.ndarray) -> np.ndarray:
            arr = np.asarray(state_flat, dtype=np.float64)
            return arr.reshape(shape_dims)

        return shape_dims, _flatten, _unflatten


__all__ = ["OpSystemSystem", "__version__"]
