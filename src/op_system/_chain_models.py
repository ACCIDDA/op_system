"""op_system._chain_models.

Pydantic models for the ``chain`` block. They hold the structural rules for one
chain; ``op_system._normalize_chains`` checks its states against the
specification and expands it into stages and transitions.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationInfo

from op_system._model_tools import (  # ruff: ignore[typing-only-first-party-import] - Pydantic reads them
    CountFromTwo,
    Text,
)


def _rate(value: object) -> str:
    """Write a rate as an expression string.

    Returns:
        The stripped expression, or a number in expression form.

    Raises:
        ValueError: If ``value`` is neither a non-empty string nor a number.
    """
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return str(float(value))
        except OverflowError as exc:
            msg = "must fit in a 64-bit float"
            raise ValueError(msg) from exc
    msg = "must be a non-empty string or number"
    raise ValueError(msg)


def _forward(value: object, info: ValidationInfo) -> object:
    """Expand one rate to every stage transition, or check the list length.

    Returns:
        One unvalidated rate per stage transition.

    Raises:
        ValueError: If ``value`` is neither a rate nor a list of the right length.
    """
    length = info.data.get("length")
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return [_rate(value)] * ((length or 2) - 1)
    edges = "rates" if length is None else f"{length - 1} rates"
    if not isinstance(value, (list, tuple)):
        msg = f"must be a string/number or a list of {edges}"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    if length is not None and len(value) != length - 1:
        msg = f"list length must be {length - 1} for chain length {length}"
        raise ValueError(msg)
    return value


def _mapping(value: object) -> object:
    if not isinstance(value, (dict, BaseModel)):
        msg = "must be a mapping"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    return value


_Rate = Annotated[str, BeforeValidator(_rate)]


class _ChainModel(BaseModel):
    """Settings shared by the chain models."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class ChainEntry(_ChainModel):
    """Transition into the first stage of a chain.

    Attributes:
        source: State that enters the chain, written ``from``.
        rate: Entry rate expression.
        catalysts: Reactants beyond ``source``, or ``"auto"``.
    """

    source: Text = Field(alias="from")
    rate: _Rate
    catalysts: Any = None


class ChainExit(_ChainModel):
    """Transition out of the last stage of a chain.

    Attributes:
        to: State that receives the outflow.
        rate: Exit rate expression; the last forward rate when omitted.
    """

    to: Text
    rate: _Rate | None = None


class Chain(_ChainModel):
    """One entry of the ``chain`` block: consecutive stages of one compartment.

    Attributes:
        name: Base name or template of the stages.
        length: Number of stages, at least 2.
        forward: Rates between consecutive stages. One rate stands for all.
        entry: Transition into the first stage.
        exit: Transition out of the last stage.
        to: Older spelling of ``exit: {to: ...}``, unused when ``exit`` is given.
        catalysts: Reactants beyond the consumed stage, or ``"auto"``.

    Examples:
        >>> Chain(name="I", length=3, forward="gamma").forward
        ('gamma', 'gamma')
    """

    name: Text
    length: CountFromTwo
    forward: Annotated[tuple[_Rate, ...], BeforeValidator(_forward)]
    entry: Annotated[ChainEntry, BeforeValidator(_mapping)] | None = None
    exit: Annotated[ChainExit, BeforeValidator(_mapping)] | None = None
    to: Text | None = None
    catalysts: Any = None
