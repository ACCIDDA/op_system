"""op_system._transition_models.

Pydantic models for one entry of the ``transitions`` block that names its source
and target. Entries with ``coord_shift`` are expanded to this form first, by
``op_system._normalize_chains``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Discriminator, Field, Tag

from op_system._infer_reactants import REACTANTS_AUTO
from op_system._model_tools import Text, mapping_of, text


def _order(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        msg = "must be a positive integer"
        raise ValueError(msg)
    return value


class Reactant(BaseModel):
    """One consumed or catalytic reactant of a transition.

    Attributes:
        state: State selector.
        order: Number of individuals that take part, at least 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Text
    order: Annotated[int, BeforeValidator(_order)]


def _reactants(value: object) -> object:
    is_auto = isinstance(value, str) and value == REACTANTS_AUTO
    if not is_auto and not isinstance(value, (list, tuple)):
        msg = f"must be a list or {REACTANTS_AUTO!r}"
        raise ValueError(msg)
    return value


def _reactants_form(value: object) -> str:
    return "<list>" if isinstance(value, (list, tuple)) else "<auto>"


_Reactants = Annotated[
    Annotated[Literal["auto"], Tag("<auto>")]
    | Annotated[tuple[Annotated[Reactant, mapping_of(Reactant)], ...], Tag("<list>")],
    Discriminator(_reactants_form),
]


class Transition(BaseModel):
    """One flow from a source state to a target state.

    Attributes:
        source: State that is depleted, written ``from`` in a dictionary. ``None``
            is an inflow from outside the system.
        to: State that receives the flow.
        rate: Rate expression.
        name: Name under which the reaction is published.
        reactants: Complete reactants of the rate, or ``"auto"`` to infer them.

    Examples:
        >>> Transition(source="S", to="I", rate="b").model_dump(exclude_unset=True)
        {'from': 'S', 'to': 'I', 'rate': 'b'}
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", serialize_by_alias=True, validate_by_name=True
    )

    source: Text | None = Field(
        default=None, validation_alias="from", serialization_alias="from"
    )
    to: Text
    rate: Text
    # The validators run before ``None`` is accepted, so only an omitted key
    # leaves these unset.
    name: Annotated[str | None, BeforeValidator(text, json_schema_input_type=str)] = (
        None
    )
    reactants: Annotated[
        _Reactants | None,
        BeforeValidator(_reactants, json_schema_input_type=_Reactants),
    ] = None
