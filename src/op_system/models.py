"""op_system.models.

Typed specifications. ``compile_spec``, ``normalize_rhs`` and ``validate_spec`` accept
an ``ExprSpec`` or a ``TransitionsSpec`` wherever they accept a dictionary, and give
the same result.

The models check the structure of a specification: field names, types and the rules
within one entry. Names that refer to another block, such as a state in a transition,
are checked when the specification is compiled.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    TypeAdapter,
    ValidationError,
)

from op_system._axis_models import Axis, AxisDomain, CategoricalAxis, ContinuousAxis
from op_system._chain_models import Chain, ChainEntry, ChainExit
from op_system._errors import InvalidRhsSpecError
from op_system._kernel_models import Kernel
from op_system._model_tools import Text, error_text, mapping_of
from op_system._shift_models import AxisShift, CoordShift
from op_system._spec_keys import spec_kind
from op_system._transition_models import Reactant, Transition

__all__ = [
    "AxisDomain",
    "AxisShift",
    "CategoricalAxis",
    "Chain",
    "ChainEntry",
    "ChainExit",
    "ContinuousAxis",
    "CoordShift",
    "ExprSpec",
    "Kernel",
    "Reactant",
    "SystemSpec",
    "Transition",
    "TransitionsSpec",
    "parse_spec",
]


def _list(value: object) -> object:
    if value is not None and not isinstance(value, (list, tuple)):
        msg = "must be a list"
        raise ValueError(msg)
    return value


def _kind(value: object) -> str:
    return str(value).strip().lower()


def _flow_form(value: object) -> str:
    shifts = isinstance(value, CoordShift) or (
        isinstance(value, Mapping) and "coord_shift" in value
    )
    return "<shift>" if shifts else "<flow>"


_Flow = Annotated[
    Annotated[Transition, mapping_of(Transition), Tag("<flow>")]
    | Annotated[CoordShift, mapping_of(CoordShift), Tag("<shift>")],
    Discriminator(_flow_form),
]
_AsList = BeforeValidator(_list)
_Names = Annotated[tuple[Text, ...], _AsList]
_Expressions = dict[Text, Text]
_Entries = Annotated[tuple[dict[str, Any], ...] | None, _AsList]
_Declarations = dict[str, Any] | None


class _SystemSpec(BaseModel):
    """Blocks that both kinds of specification have."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: _Names = Field(description="State names or templates, such as 'S[age]'.")
    axes: Annotated[tuple[Axis, ...] | None, _AsList] = Field(
        default=None, description="Axes of the state and parameter templates."
    )
    aliases: _Expressions | None = Field(
        default=None, description="Named expressions, by name or template."
    )
    chain: Annotated[
        tuple[Annotated[Chain, mapping_of(Chain)], ...] | None, _AsList
    ] = Field(default=None, description="Chains of consecutive stages.")
    kernels: Annotated[
        tuple[Annotated[Kernel, mapping_of(Kernel)], ...] | None, _AsList
    ] = Field(default=None, description="Named kernels between coordinates.")
    operators: _Entries = Field(
        default=None, description="Operators for a numerical engine to apply."
    )
    constraints: _Entries = Field(
        default=None, description="Coordinate combinations to leave out."
    )
    initial_state: _Declarations = Field(
        default=None, description="Initial value, by state name or template."
    )
    observables: _Declarations = Field(
        default=None, description="Derived outputs, by name."
    )
    impulses: _Entries = Field(default=None, description="Scheduled state updates.")
    parameters: _Declarations = Field(
        default=None, description="Parameter declarations, by name."
    )
    state_metadata: _Declarations = Field(
        default=None, description="State declarations, by name."
    )
    gauges: _Entries = Field(default=None, description="Scaling symmetries.")
    factorize_axes: Annotated[tuple[Text, ...] | None, _AsList] = Field(
        default=None, description="Axes along which cells evolve independently."
    )
    time_axis: Text = Field(default="time", description="Name of the time axis.")
    time_interpolation: Literal["linear", "previous"] = Field(
        default="linear", description="How time-indexed parameters are read."
    )
    sources: Any = Field(default=None, description="Passed on as metadata.")
    couplings: Any = Field(default=None, description="Passed on as metadata.")
    meta: _Declarations = Field(default=None, description="Free metadata.")


class ExprSpec(_SystemSpec):
    """A system given by one rate-of-change equation per state.

    Attributes:
        kind: Always ``"expr"``.
        equations: Rate of change, by state name or template.
        state_axes: Axes of each state, by name.

    Examples:
        >>> from op_system import compile_spec
        >>> spec = ExprSpec(state=("x",), equations={"x": "-rate*x"})
        >>> compile_spec(spec).param_names
        ('rate',)
    """

    kind: Annotated[Literal["expr"], BeforeValidator(_kind)] = "expr"
    equations: _Expressions
    state_axes: dict[Text, _Names] | None = None


class TransitionsSpec(_SystemSpec):
    """A system given by flows between states.

    Attributes:
        kind: Always ``"transitions"``.
        transitions: Flows: a ``Transition`` names its source and target, and a
            ``CoordShift`` moves between coordinates of an axis.
        sparse_routing: Fixed routing tables, by parameter name.

    Examples:
        >>> from op_system import compile_spec
        >>> spec = TransitionsSpec(
        ...     state=("S", "I"),
        ...     transitions=(Transition(source="S", to="I", rate="beta*I"),),
        ... )
        >>> compile_spec(spec).state_names
        ('S', 'I')
    """

    kind: Annotated[Literal["transitions"], BeforeValidator(_kind)] = "transitions"
    transitions: Annotated[tuple[_Flow, ...], _AsList]
    sparse_routing: _Declarations = None


def _system_form(value: object) -> str | None:
    if isinstance(value, (ExprSpec, TransitionsSpec)):
        return f"<{value.kind}>"
    kind = spec_kind(value) if isinstance(value, Mapping) else ""
    return f"<{kind}>" if kind in {"expr", "transitions"} else None


SystemSpec = Annotated[
    Annotated[ExprSpec, Tag("<expr>")]
    | Annotated[TransitionsSpec, Tag("<transitions>")],
    Discriminator(
        _system_form,
        custom_error_type="system_kind",
        custom_error_message="must be a mapping of kind 'expr' or 'transitions'",
    ),
]
"""A specification of either kind, for use in the fields of other Pydantic models."""

_ADAPTER: TypeAdapter[ExprSpec | TransitionsSpec] = TypeAdapter(SystemSpec)


def parse_spec(spec: Mapping[str, Any]) -> ExprSpec | TransitionsSpec:
    """Check the structure of a specification and return its typed form.

    Without ``kind``, a specification with ``transitions`` and no ``equations`` is of
    the kind ``"transitions"``.

    Args:
        spec: Specification as a dictionary, such as one read from YAML.

    Returns:
        The model for the kind of specification.

    Raises:
        InvalidRhsSpecError: If the structure is invalid. The message names every
            invalid field. Unlike ``compile_spec``, which warns, this rejects unknown
            keys.

    Examples:
        >>> parse_spec({"state": ["x"], "equations": {"x": "-x"}}).kind
        'expr'
    """
    try:
        return _ADAPTER.validate_python(spec, by_alias=True, by_name=False)
    except ValidationError as exc:
        detail = error_text(exc, where="", missing={})
        raise InvalidRhsSpecError(detail=detail) from exc


def _plain(value: object) -> object:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def as_mapping(spec: object) -> Any:  # ruff: ignore[any-type]
    """Write a typed specification as the dictionary that normalization reads.

    Returns:
        A new dictionary with the given fields, or ``spec`` itself if it is not a
        typed specification.
    """
    if not isinstance(spec, (ExprSpec, TransitionsSpec)):
        return spec
    given = spec.model_dump(by_alias=True, exclude_unset=True)
    fields = {key: _plain(item) for key, item in given.items() if item is not None}
    return {"kind": spec.kind} | fields
