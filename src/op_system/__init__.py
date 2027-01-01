"""op_system.

Domain-agnostic RHS specification + compilation utilities.

Documented alpha façade
-----------------------
Primary user entrypoints:
- `compile_spec`: Validate, normalize, and compile a RHS specification in one step.
- `normalize_rhs`: Validate and normalize a YAML-friendly RHS specification.
- `compile_rhs`: Compile a `NormalizedRhs` into an efficient callable RHS.

Core data structures:
- `NormalizedRhs`
- `CompiledRhs`
- `OperatorDescriptor`

Design guarantees:
- No dependency on provider/adapters (eg flepimop2).
- Compatibility changes for downstream engines are recorded in the changelog.
- Forward-compatible with multiphysics extensions.
"""

from __future__ import annotations

import warnings
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Final, Literal

from op_system._array import array_namespace
from op_system._axis_kernel import (
    AXIS_KERNEL_FORMS,
    axis_kernel_generator_rhs,
    axis_kernel_redistribute,
    validate_axis_kernel_matrix,
)
from op_system._block_axes import BlockAxisInfo
from op_system._identifer_string import IdentifierString
from op_system._jump_integral import (
    JUMP_INTEGRAL_BOUNDARIES,
    JUMP_INTEGRAL_DIRECTIONS,
    JUMP_INTEGRAL_FORMS,
    jump_integral_generator,
    jump_integral_rhs,
    validate_jump_integral_kernel,
)
from op_system._normalize import _normalize_rhs
from op_system._operators import OperatorDescriptor
from op_system._reactions import ReactionGap
from op_system._spec_keys import UnknownSpecKeyWarning, warn_unknown_keys
from op_system._state_string import StateString
from op_system._typing import Array, HistoryProvider
from op_system._validate import ShapeGroup, ValidationReport, validate_spec
from op_system.models import ExprSpec, TransitionsSpec, as_mapping

from .actions import NativeStateActions, state_actions
from .balances import (
    BalanceCoverageGap,
    ReactionBalanceLaw,
    ReactionBalanceReport,
    ReactionBalanceSource,
    reaction_balances,
)
from .compile import (
    BodyEvalFn,
    CompiledReactant,
    CompiledReaction,
    CompiledRhs,
    EvalFn,
    PytreeEvalFn,
    ReactionPropensityFn,
    StateDict,
    compile_rhs,
)
from .coordinates import CoordinateResult, StateCoordinateView
from .dependencies import (
    BlockStructure,
    DependencyRows,
    DependencyStructure,
    dependency_structure,
)
from .diagram import DiagramTransition, TransitionDiagram, export_transition_diagram
from .gauges import (
    GaugeCoordinates,
    GaugeFixMap,
    GaugeInfo,
    GaugeVerification,
    InvariantCoordinate,
    ScalingGauge,
)
from .identity import StructuralModelIdentity, structural_model_json
from .impulses import CompiledImpulse, ImpulseUpdate
from .latex import LatexEquation, LatexExport, LatexSymbol, export_latex
from .observables import CompiledObservable, ObservableEvalFn, ObservablePytreeEvalFn
from .portable import IRRecord, PortableIR, export_ir
from .qualification import (
    InvariantCheck,
    QualificationConfig,
    QualificationFixture,
    QualificationReport,
    qualify_rhs,
)
from .specs import (
    AxisDeclaration,
    AxisMeasure,
    ExpressionString,
    ExprRhs,
    NormalizedRhs,
    ObservableDefinition,
    ObservableReduction,
    ParameterDeclaration,
    ParameterSupport,
    StateDeclaration,
    TransitionsRhs,
    normalize_expr_rhs,
    normalize_rhs,
    normalize_transitions_rhs,
)
from .symbolic import (
    DerivativeValues,
    JuliaExport,
    SymbolicDerivatives,
    export_julia,
    julia_rhs,
    symbolic_derivatives,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

# -----------------------------------------------------------------------------
# Versioning & capability metadata
# -----------------------------------------------------------------------------

__version__ = version("op_system")

SUPPORTED_RHS_KINDS: tuple[str, ...] = ("expr", "transitions")  # ruff: ignore[non-empty-init-module]
DEFAULT_ARRAY_BACKEND: Final[Literal["numpy", "jax"]] = "numpy"  # ruff: ignore[non-empty-init-module]

# Reserved for forward compatibility
EXPERIMENTAL_FEATURES: frozenset[str] = frozenset()  # ruff: ignore[non-empty-init-module]

# -----------------------------------------------------------------------------
# High-level public façade
# -----------------------------------------------------------------------------


def compile_spec(  # ruff: ignore[non-empty-init-module]
    spec: Mapping[str, Any] | ExprSpec | TransitionsSpec,
    *,
    xp: object | None = None,
    backend: Literal["numpy", "jax"] = DEFAULT_ARRAY_BACKEND,
    detect_gauges: bool = False,
    gauge_fix: Mapping[str, float] | None = None,
) -> CompiledRhs:
    """
    Validate, normalize, and compile a RHS specification in one call.

    This is the recommended public entrypoint for most users and adapters.

    The compiled ``eval_fn`` is **namespace-polymorphic**: it infers its
    array namespace from the input ``y`` at call time
    (through ``array_api_compat.array_namespace``), so one callable handles
    NumPy, JAX (concrete and traced), and other qualified array namespaces
    natively. This selects array operations; a downstream numerical engine
    separately selects integration methods. No compile-time namespace
    selection is required.

    Args:
        spec: Raw RHS specification mapping (YAML/JSON friendly), or its typed form
            from ``op_system.models``.
        detect_gauges: Opt in to conservative structural scaling detection.
        gauge_fix: Positive scalar anchors for the reported scaling action.
        xp: **Deprecated.** Formerly the compile-time array namespace.
            Now ignored — see ``compile_rhs`` for details.
            Will be removed in a future release.
        backend: **Deprecated.** Formerly selected the compile-time
            array namespace (``"numpy"`` or ``"jax"``). Now ignored. Will be
            removed in a future release.

    Returns:
        CompiledRhs: Runnable RHS callable container.

    Examples:
        >>> import numpy as np
        >>> compiled = compile_spec({
        ...     "kind": "expr",
        ...     "state": ["x"],
        ...     "equations": {"x": "-rate*x"},
        ... })
        >>> compiled.template_shapes
        {'x': ()}
        >>> compiled.eval_fn(0.0, np.array([4.0]), rate=0.5).tolist()
        [-2.0]
    """
    if xp is not None or backend != DEFAULT_ARRAY_BACKEND:
        warnings.warn(
            "compile_spec(xp=..., backend=...) is deprecated and ignored. "
            "The compiled eval_fn now infers its array namespace from the "
            "input `y` at call time; pass JAX arrays for a JAX-native call, "
            "NumPy arrays for a NumPy call, or Torch tensors for a Torch "
            "call. These kwargs will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )

    spec = as_mapping(spec)
    warn_unknown_keys(spec, stacklevel=2)
    rhs = _normalize_rhs(spec)
    return compile_rhs(rhs, detect_gauges=detect_gauges, gauge_fix=gauge_fix)


# -----------------------------------------------------------------------------
# Public export surface
# -----------------------------------------------------------------------------

__all__ = [
    "AXIS_KERNEL_FORMS",
    "DEFAULT_ARRAY_BACKEND",
    "EXPERIMENTAL_FEATURES",
    "JUMP_INTEGRAL_BOUNDARIES",
    "JUMP_INTEGRAL_DIRECTIONS",
    "JUMP_INTEGRAL_FORMS",
    "SUPPORTED_RHS_KINDS",
    "Array",
    "AxisDeclaration",
    "AxisMeasure",
    "BalanceCoverageGap",
    "BlockAxisInfo",
    "BlockStructure",
    "BodyEvalFn",
    "CompiledImpulse",
    "CompiledObservable",
    "CompiledReactant",
    "CompiledReaction",
    "CompiledRhs",
    "CoordinateResult",
    "DependencyRows",
    "DependencyStructure",
    "DerivativeValues",
    "DiagramTransition",
    "EvalFn",
    "ExprRhs",
    "ExpressionString",
    "GaugeCoordinates",
    "GaugeFixMap",
    "GaugeInfo",
    "GaugeVerification",
    "HistoryProvider",
    "IRRecord",
    "IdentifierString",
    "ImpulseUpdate",
    "InvariantCheck",
    "InvariantCoordinate",
    "JuliaExport",
    "LatexEquation",
    "LatexExport",
    "LatexSymbol",
    "NativeStateActions",
    "NormalizedRhs",
    "ObservableDefinition",
    "ObservableEvalFn",
    "ObservablePytreeEvalFn",
    "ObservableReduction",
    "OperatorDescriptor",
    "ParameterDeclaration",
    "ParameterSupport",
    "PortableIR",
    "PytreeEvalFn",
    "QualificationConfig",
    "QualificationFixture",
    "QualificationReport",
    "ReactionBalanceLaw",
    "ReactionBalanceReport",
    "ReactionBalanceSource",
    "ReactionGap",
    "ReactionPropensityFn",
    "ScalingGauge",
    "ShapeGroup",
    "StateCoordinateView",
    "StateDeclaration",
    "StateDict",
    "StateString",
    "StructuralModelIdentity",
    "SymbolicDerivatives",
    "TransitionDiagram",
    "TransitionsRhs",
    "UnknownSpecKeyWarning",
    "ValidationReport",
    "__version__",
    "array_namespace",
    "axis_kernel_generator_rhs",
    "axis_kernel_redistribute",
    "compile_rhs",
    "compile_spec",
    "dependency_structure",
    "export_ir",
    "export_julia",
    "export_latex",
    "export_transition_diagram",
    "julia_rhs",
    "jump_integral_generator",
    "jump_integral_rhs",
    "normalize_expr_rhs",
    "normalize_rhs",
    "normalize_transitions_rhs",
    "qualify_rhs",
    "reaction_balances",
    "state_actions",
    "structural_model_json",
    "symbolic_derivatives",
    "validate_axis_kernel_matrix",
    "validate_jump_integral_kernel",
    "validate_spec",
]
