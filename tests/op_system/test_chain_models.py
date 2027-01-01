"""The chain models hold the same rules that normalization applies."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from op_system import UnknownSpecKeyWarning, normalize_rhs
from op_system._chain_models import Chain
from op_system._errors import InvalidRhsSpecError


def _spec(chain: object, kind: str = "transitions") -> dict[str, object]:
    spec: dict[str, object] = {"kind": kind, "state": ["S", "R"], "chain": [chain]}
    if kind == "expr":
        return spec | {"equations": {"S": "-b * S"}}
    return spec | {"transitions": []}


def _chain(**changes: object) -> dict[str, object]:
    chain: dict[str, object] = {
        "name": "I",
        "length": 3,
        "forward": "g",
        "entry": {"from": "S", "rate": "b"},
        "exit": {"to": "R"},
    }
    return chain | changes


@pytest.mark.parametrize("kind", ["expr", "transitions"])
def test_every_invalid_field_is_reported_at_once(kind: str) -> None:
    """Both kinds of specification report nested fields by their place."""
    chain = {
        "name": " ",
        "length": 2.5,
        "forward": ["g", True],
        "entry": {"from": "S"},
        "exit": "R",
    }
    with pytest.raises(InvalidRhsSpecError) as caught:
        normalize_rhs(_spec(chain, kind))
    assert (caught.value.detail or "").split("; ") == [
        "chain[0].name must be a non-empty string",
        "chain[0].length must be an integer >= 2",
        "chain[0].forward[1] must be a non-empty string or number",
        "chain[0].entry.rate must be a non-empty string or number",
        "chain[0].exit must be a mapping",
    ]


@pytest.mark.parametrize(
    ("changes", "detail"),
    [
        ({"forward": ["g"]}, "forward list length must be 2 for chain length 3"),
        ({"forward": None}, "forward must be a string/number or a list of 2 rates"),
        ({"forward": 10**400}, "forward must fit in a 64-bit float"),
        ({"entry": {"from": "Q", "rate": 1}}, "entry.from='Q' not in state"),
        ({"exit": None, "to": "Q"}, "exit.to='Q' not in state"),
        ({"exit": None, "to": ""}, "to must be a non-empty string"),
    ],
)
def test_errors_name_the_field(changes: dict[str, object], detail: str) -> None:
    """Rules that use other fields or the declared states name their field."""
    with pytest.raises(InvalidRhsSpecError) as caught:
        normalize_rhs(_spec(_chain(**changes)))
    assert detail in (caught.value.detail or "")


def test_both_spellings_of_the_exit_give_the_same_model() -> None:
    """``to`` is the older form of ``exit``, which takes precedence."""
    new = normalize_rhs(_spec(_chain(exit={"to": "R"})))
    old = normalize_rhs(_spec(_chain(exit=None, to="R")))
    both = normalize_rhs(_spec(_chain(exit={"to": "R"}, to=3)))
    assert new.equations == old.equations == both.equations


def test_chain_models_reject_unknown_fields() -> None:
    """The models are strict; normalization only warns about unknown keys."""
    raw = _chain(entry={"from": "S", "rate": "b", "colour": "red"})
    with pytest.raises(ValidationError, match="colour"):
        Chain.model_validate(raw)
    with pytest.warns(UnknownSpecKeyWarning, match="colour"):
        normalize_rhs(_spec(raw))
