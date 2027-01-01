"""op_system._kernel_models.

Pydantic model for one entry of the ``kernels`` block.
``op_system._normalize_kernels`` checks its axes against the specification.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationInfo

from op_system._model_tools import (  # ruff: ignore[typing-only-first-party-import] - Pydantic reads them
    Text,
)

#: Parameters that each analytic form needs when no ``value`` is given.
KERNEL_FORMS: dict[str, tuple[str, ...]] = {
    "erfc": ("scale", "sigma"),
    "gaussian": ("scale", "sigma"),
    "exponential": ("scale", "lambda"),
    "gamma": ("scale", "k", "theta"),
    "power_law": ("scale", "sigma", "p"),
    "custom_value": (),
}


def _axes(value: object) -> object:
    if value is not None and (not isinstance(value, (list, tuple)) or not value):
        msg = "must be a non-empty list if provided"
        raise ValueError(msg)
    return value


def _kind(value: object) -> str:
    return str(value).strip().lower()


def _form(value: object, info: ValidationInfo) -> str:
    if not isinstance(value, str) or not value.strip():
        if info.data.get("value") is not None:
            return "custom_value"
        msg = "is required when value is not provided"
        raise ValueError(msg)
    form = value.strip().lower()
    if form not in KERNEL_FORMS:
        msg = f"{form!r} is not supported"
        raise ValueError(msg)
    return form


def _params(value: object, info: ValidationInfo) -> object:
    given = info.data.get("value") is not None
    if given and value is None:
        return None
    if not isinstance(value, dict):
        msg = "must be a mapping"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    required = () if given else KERNEL_FORMS.get(info.data.get("form", ""), ())
    missing = [repr(key) for key in required if key not in value]
    if missing:
        plural = "s" if len(missing) > 1 else ""
        msg = f"missing required key{plural} {', '.join(missing)}"
        raise ValueError(msg)
    return value


class Kernel(BaseModel):
    """One entry of the ``kernels`` block.

    Attributes:
        name: Unique kernel name.
        axes: Axes that the kernel connects.
        kind: Free description, ``"analytic"`` by default.
        value: Explicit value. When given, ``form`` and ``params`` are optional.
        form: Name of the analytic form, a key of ``KERNEL_FORMS``.
        params: Parameters of the form, as numbers or expressions.

    Examples:
        >>> Kernel(name="K", value=0.5).form
        'custom_value'
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Text
    axes: Annotated[tuple[Text, ...] | None, BeforeValidator(_axes)] = None
    kind: Annotated[str, BeforeValidator(_kind)] = "analytic"
    # ``form`` and ``params`` depend on the fields above them.
    value: Any = None
    form: Annotated[str, BeforeValidator(_form)] = Field(
        default="", validate_default=True
    )
    params: Annotated[
        Any, BeforeValidator(_params, json_schema_input_type=dict[str, Any] | None)
    ] = Field(default=None, validate_default=True)
