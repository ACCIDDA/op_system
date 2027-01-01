"""op_system._operator_models.

Pydantic models for one entry of the ``operators`` block, by the kind of operator.
``op_system._normalize_kernels`` checks what depends on other blocks: the declared
axes and their coordinates, and the states in ``apply_to``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    TypeAdapter,
    model_validator,
)

from op_system._axis_models import non_empty_list
from op_system._model_tools import Text, fail, known_fields, mapping_of


def _scalar(value: object) -> str | float:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = "must be a non-empty string or number"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    return float(value)


def _lower(value: object) -> str | None:
    return value.strip().lower() if isinstance(value, str) else None


def _one_of(*allowed: str) -> BeforeValidator:
    """Read a word without regard to case, and name the allowed ones in the error.

    Returns:
        A validator to place in front of a field of a ``Literal`` type.
    """

    def check(value: object) -> object:
        word = _lower(value)
        if word not in allowed:
            names = ", ".join(repr(name) for name in allowed)
            msg = f"must be {names}" if len(allowed) == 1 else f"must be one of {names}"
            raise ValueError(msg)
        return word

    return BeforeValidator(check)


def _parameter(value: object) -> str:
    if not isinstance(value, str) or not value.strip().isidentifier():
        msg = "must name a parameter"
        raise ValueError(msg)
    return value.strip()


def _mapping(value: object) -> object:
    # A descriptor of a compiled model has read-only mappings.
    if not isinstance(value, Mapping):
        msg = "must be a mapping"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    return dict(value)


def _matrix_params(value: object) -> object:
    if not isinstance(value, Mapping) or set(value) != {"matrix"}:
        msg = "must be a mapping that contains only 'matrix'"
        raise ValueError(msg)
    return dict(value)


def _other_kind(value: str) -> str:
    if value in _MODELS:
        msg = f"{value!r} has its own model, {_MODELS[value].__name__}"
        raise ValueError(msg)
    return value


def _require_kind(schema: dict[str, Any]) -> None:
    # Python code may leave out the kind, as the class says it. A dictionary may not.
    schema["required"] = ["kind", *(k for k in schema["required"] if k != "kind")]


Scalar = Annotated[
    str | float, BeforeValidator(_scalar, json_schema_input_type=str | float)
]
_Parameter = Annotated[str, BeforeValidator(_parameter)]
_Word = Annotated[Text, BeforeValidator(_lower)]
_Names = Annotated[tuple[Text, ...], BeforeValidator(non_empty_list)]
_ParameterAxes = Annotated[
    dict[Text, tuple[Text, ...]], BeforeValidator(_mapping, json_schema_input_type=dict)
]


class _OperatorModel(BaseModel):
    """Settings and fields shared by every kind of operator."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", json_schema_extra=_require_kind
    )

    axis: Text = Field(description="Axis along which the operator acts.")
    name: Text | None = Field(default=None, description="Name for the engine.")
    apply_to: _Names | None = Field(
        default=None, description="States that it acts on; all with the axis if unset."
    )

    @model_validator(mode="after")
    def _write_kind(self) -> Self:
        # ``as_mapping`` leaves out defaults, but the compiler has none for this one.
        self.__pydantic_fields_set__.add("kind")
        return self


class AdvectionOperator(_OperatorModel):
    """Movement along the order of an axis, also as ``kind="transport"``.

    Attributes:
        kind: ``"advection"`` or ``"transport"``.
        velocity: Velocity, as a number or the name of a parameter.
        direction: Sign of the velocity: positive for ``"increasing"``. Without it the
            velocity has its own sign.
        bc: Boundary condition, such as ``"absorbing"`` or ``"periodic"``.

    Examples:
        >>> AdvectionOperator(axis="imm", velocity="waning").kind
        'advection'
    """

    kind: Annotated[
        Literal["advection", "transport"], _one_of("advection", "transport")
    ] = "advection"
    velocity: Scalar
    direction: (
        Annotated[
            Literal["increasing", "decreasing"], _one_of("increasing", "decreasing")
        ]
        | None
    ) = None
    bc: Text | None = None


class JumpKernel(BaseModel):
    """Matrix of a jump integral.

    Attributes:
        form: Always ``"matrix"``.
        params: The name of the matrix parameter, as ``{"matrix": name}``.
        param_axes: Axes of the matrix, as ``{name: [axis, axis]}``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    form: Annotated[Literal["matrix"], _one_of("matrix")] = "matrix"
    params: Annotated[
        dict[Literal["matrix"], _Parameter],
        BeforeValidator(_matrix_params, json_schema_input_type=dict[str, str]),
    ]
    param_axes: _ParameterAxes

    @model_validator(mode="after")
    def _write_form(self) -> Self:
        # ``as_mapping`` leaves out defaults, but the compiler has none for this one.
        self.__pydantic_fields_set__.add("form")
        return self


class JumpIntegralOperator(_OperatorModel):
    """Conservative jumps between the coordinates of an axis.

    Attributes:
        kind: Always ``"jump_integral"``.
        rate: Scale of all jumps, as a number or the name of a parameter.
        kernel: Matrix with sources in rows and targets in columns.
        direction: Jumps to keep, in the order of the coordinates.
        bc: Always ``"reflecting"``.
    """

    kind: Annotated[Literal["jump_integral"], _one_of("jump_integral")] = (
        "jump_integral"
    )
    rate: Scalar
    kernel: Annotated[JumpKernel, mapping_of(JumpKernel)]
    direction: Annotated[
        Literal["up", "down", "both"], _one_of("up", "down", "both")
    ] = "both"
    bc: Annotated[Literal["reflecting"], _one_of("reflecting")] = "reflecting"

    @model_validator(mode="after")
    def _matrix_has_the_axis(self) -> Self:
        _check_matrix_axes(self.kernel.params["matrix"], self.kernel, self.axis)
        return self


class KernelTransfer(BaseModel):
    """Flow between two coordinates of another axis, redistributed by a kernel.

    Attributes:
        axis: The other axis.
        source: Coordinate that the flow leaves.
        target: Coordinate that it enters.
        rate: Parameters whose product is the rate. They are also in ``params``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    axis: str
    source: str
    target: str
    rate: Annotated[tuple[str, ...], BeforeValidator(non_empty_list)]


class AxisKernel(BaseModel):
    """Matrix of an axis kernel.

    Attributes:
        form: ``"generator"`` for rates, ``"stochastic"`` for probabilities.
        params: Parameter names by role, with the matrix as ``"matrix"``.
        param_axes: Axes of the matrix, as ``{name: [axis, axis]}``.
        transfer: Flow that a ``"stochastic"`` kernel redistributes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    form: Annotated[
        Literal["generator", "stochastic"], _one_of("generator", "stochastic")
    ]
    params: Annotated[
        dict[str, Any], BeforeValidator(_mapping, json_schema_input_type=dict)
    ]
    param_axes: _ParameterAxes
    transfer: Annotated[KernelTransfer, mapping_of(KernelTransfer)] | None = None

    @model_validator(mode="after")
    def _names_belong_together(self) -> Self:
        matrix = self.params.get("matrix")
        if not isinstance(matrix, str) or not matrix.isidentifier():
            fail("must name a parameter", field="params.matrix")
        if self.transfer is None:
            return self
        if self.form != "stochastic":
            fail("requires form 'stochastic'", field="transfer")
        given = [value for value in self.params.values() if isinstance(value, str)]
        if any(name not in given for name in self.transfer.rate):
            fail(
                "must list parameter names that also appear in kernel.params",
                field="transfer.rate",
            )
        return self


class AxisKernelOperator(_OperatorModel):
    """Redistribution along an axis by a matrix.

    Attributes:
        kind: Always ``"axis_kernel"``.
        kernel: The matrix and, if it acts on a flow, the transfer.
        velocity: Optional scale, as a number or the name of a parameter.
        bc: Boundary condition for the engine.
    """

    kind: Annotated[Literal["axis_kernel"], _one_of("axis_kernel")] = "axis_kernel"
    kernel: Annotated[AxisKernel, mapping_of(AxisKernel)]
    velocity: Scalar | None = None
    bc: Text | None = None

    @model_validator(mode="after")
    def _kernel_has_the_axis(self) -> Self:
        _check_matrix_axes(str(self.kernel.params["matrix"]), self.kernel, self.axis)
        transfer = self.kernel.transfer
        if transfer is not None and transfer.axis == self.axis:
            fail("must name a different axis", field="kernel.transfer.axis")
        return self


class CustomOperator(_OperatorModel):
    """An operator of another kind, such as ``"diffusion"``, for the engine to read.

    Attributes:
        kind: Any kind without a model of its own.
        velocity: Velocity, as a number or the name of a parameter.
        rate: Rate or coefficient, as a number or the name of a parameter.
        direction: Direction in the words of the engine.
        bc: Boundary condition.
        kernel: Kernel in the form that the engine reads.

    Examples:
        >>> CustomOperator(kind="diffusion", axis="x", rate="D").rate
        'D'
    """

    kind: Annotated[_Word, AfterValidator(_other_kind)] = Field(
        # The kinds of the other models, so that a JSON entry matches one model only.
        json_schema_extra={
            "not": {"enum": ["advection", "transport", "jump_integral", "axis_kernel"]}
        }
    )
    velocity: Scalar | None = None
    rate: Scalar | None = None
    direction: Text | None = None
    bc: Text | None = None
    kernel: (
        Annotated[
            dict[str, Any], BeforeValidator(_mapping, json_schema_input_type=dict)
        ]
        | None
    ) = None


def _check_matrix_axes(matrix: str, kernel: JumpKernel | AxisKernel, axis: str) -> None:
    if kernel.param_axes.get(matrix) != (axis, axis):
        fail(f"must be [{axis}, {axis}]", field=f"kernel.param_axes[{matrix!r}]")


_MODELS: dict[object, type[_OperatorModel]] = {
    "advection": AdvectionOperator,
    "transport": AdvectionOperator,
    "jump_integral": JumpIntegralOperator,
    "axis_kernel": AxisKernelOperator,
}


def operator_model(value: object) -> type[_OperatorModel]:
    """Find the model for an operator, as a dictionary or a model.

    Returns:
        The model for its kind.
    """
    if isinstance(value, _OperatorModel):
        return next(
            (model for model in _MODELS.values() if isinstance(value, model)),
            CustomOperator,
        )
    kind = value.get("kind") if isinstance(value, dict) else None
    return _MODELS.get(_lower(kind), CustomOperator)


def _tag(value: object) -> str:
    return f"<{operator_model(value).__name__}>"


Operator = Annotated[
    Annotated[
        AdvectionOperator, mapping_of(AdvectionOperator), Tag("<AdvectionOperator>")
    ]
    | Annotated[
        JumpIntegralOperator,
        mapping_of(JumpIntegralOperator),
        Tag("<JumpIntegralOperator>"),
    ]
    | Annotated[
        AxisKernelOperator, mapping_of(AxisKernelOperator), Tag("<AxisKernelOperator>")
    ]
    | Annotated[CustomOperator, mapping_of(CustomOperator), Tag("<CustomOperator>")],
    Discriminator(_tag),
]
"""One entry of the ``operators`` block."""

OPERATOR: TypeAdapter[
    AdvectionOperator | JumpIntegralOperator | AxisKernelOperator | CustomOperator
] = TypeAdapter(Operator)


def known_operator_fields(value: object) -> object:
    """Keep the keys that the model of an operator reads, also in its kernel.

    Returns:
        A new dictionary, or ``value`` itself if it is not a dictionary.
    """
    model = operator_model(value)
    fields = known_fields(value, model)
    if not isinstance(fields, dict) or not isinstance(fields.get("kernel"), Mapping):
        return fields
    kernel: object = dict(fields["kernel"])
    if model is JumpIntegralOperator:
        kernel = known_fields(kernel, JumpKernel)
    elif model is AxisKernelOperator:
        kernel = known_fields(kernel, AxisKernel)
        if isinstance(kernel, dict) and isinstance(kernel.get("transfer"), Mapping):
            transfer = known_fields(dict(kernel["transfer"]), KernelTransfer)
            kernel = {**kernel, "transfer": transfer}
    return {**fields, "kernel": kernel}


def write_operator(
    entry: Mapping[str, Any], operator: _OperatorModel
) -> dict[str, Any]:
    """Write the values that the model read into the entry of an operator.

    The entry is then the same whether it came from a dictionary or from a model.

    Returns:
        A new entry. Keys that the kind does not read stay, and unset ones are left out.
    """
    return _write(entry, operator.model_dump(exclude_none=True), type(operator))


def _write(
    entry: Mapping[str, Any], values: Mapping[str, Any], model: type[BaseModel]
) -> dict[str, Any]:
    out = {key: value for key, value in entry.items() if key not in model.model_fields}
    for key, value in values.items():
        nested = _BLOCKS.get((model, key))
        if nested is not None:
            out[key] = _write(entry[key], value, nested)
        elif key == "param_axes":
            out[key] = {name: list(axes) for name, axes in value.items()}
        else:
            out[key] = list(value) if isinstance(value, tuple) else value
    return out


_BLOCKS: dict[tuple[type[BaseModel], str], type[BaseModel]] = {
    (JumpIntegralOperator, "kernel"): JumpKernel,
    (AxisKernelOperator, "kernel"): AxisKernel,
    (AxisKernel, "transfer"): KernelTransfer,
}
