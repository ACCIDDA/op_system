"""The coord_shift model holds the same rules that normalization applies."""

from __future__ import annotations

from typing import Any

import pytest

from op_system import normalize_rhs
from op_system._errors import InvalidRhsSpecError
from op_system._shift_models import AxisShift, CoordShift, is_axis_shift

_WIDE = {"axis": "age", "boundary": "stay"}


def _spec(entry: object, *, state: str = "S[age]") -> dict[str, Any]:
    return {
        "kind": "transitions",
        "axes": [{"name": "age", "coords": ["y", "m", "o"]}],
        "state": [state, "C"],
        "transitions": [{"from": "C", "to": "C", "rate": "0"}, entry],
    }


def _detail(**changes: object) -> str:
    entry = {"coord_shift": {"age": "y -> m"}, "apply_to": ["S"], "rate": "g"}
    with pytest.raises(InvalidRhsSpecError) as caught:
        normalize_rhs(_spec(entry | changes))
    return caught.value.detail or ""


def test_every_invalid_field_is_reported_at_once() -> None:
    """Both levels of the entry are checked together."""
    shift = {"axis": "", "step": 0, "boundary": "zz", "stp": 1}
    catalysts = [{"state": "C", "order": 0}]
    detail = _detail(coord_shift=shift, apply_to=[], name="", catalysts=catalysts)
    assert detail.split("; ") == [
        "transitions[1].coord_shift.axis must be a non-empty string",
        "transitions[1].coord_shift.step must be a nonzero integer, not 0",
        (
            "transitions[1].coord_shift.boundary must be one of "
            "['absorb', 'stay', 'error'], not 'zz'"
        ),
        "transitions[1].coord_shift.stp is not a known field",
        "transitions[1].apply_to must be a non-empty list",
        "transitions[1].name must be a non-empty string",
        "transitions[1].catalysts[0].order must be a positive integer",
    ]


@pytest.mark.parametrize(
    ("changes", "detail"),
    [
        ({"coord_shift": None}, ".coord_shift must be a mapping"),
        (
            {"coord_shift": {}},
            ".coord_shift must be a mapping with exactly one axis entry",
        ),
        ({"coord_shift": {5: "y -> m"}}, ".coord_shift must name its axis"),
        (
            {"coord_shift": {"age": "y -> m -> o"}},
            ".coord_shift.age must be 'from_coord -> to_coord'",
        ),
        ({"coord_shift": {"zz": "y -> m"}}, ".coord_shift axis 'zz' is not defined"),
        ({"coord_shift": {"age": "y -> z"}}, ".coord_shift coordinate 'z' not in axis"),
        ({"coord_shift": _WIDE | {"axis": "zz"}}, ".coord_shift axis 'zz' is not"),
        ({"coord_shift": _WIDE | {"step": 3}}, ".coord_shift.step must be smaller"),
        ({"coord_shift": {"axis": "age"}}, ".coord_shift step +1 on axis 'age' moves"),
        ({"coord_shift": _WIDE | {"rate": "b"}}, ".rate is given both here and in"),
        ({"rate": None}, ".rate must be a non-empty string"),
        (
            {"coord_shift": _WIDE | {"rate": 3}, "rate": None},
            ".coord_shift.rate must be a non-empty string",
        ),
        ({"reactants": []}, " uses coord_shift, which does not accept 'reactants'"),
        ({"catalysts": "C"}, ".catalysts must be a list or 'auto'"),
        ({"apply_to": ["S", 3]}, ".apply_to[1] must be a non-empty string"),
    ],
)
def test_errors_name_the_entry(changes: dict[str, object], detail: str) -> None:
    """Every message starts with the place in the specification."""
    assert _detail(**changes).startswith(f"transitions[1]{detail}")


def test_catalysts_are_checked_for_states_written_cell_by_cell() -> None:
    """Such states ignore valid catalysts, but an invalid one is an error."""
    entry = {
        "coord_shift": {"age": "y -> m"},
        "apply_to": ["S"],
        "rate": "g",
        "catalysts": [{"state": "C"}],
    }
    spec = _spec(entry) | {"state": ["S[age=y]", "S[age=m]", "S[age=o]", "C"]}
    with pytest.raises(InvalidRhsSpecError, match=r"catalysts\[0\]\.order"):
        normalize_rhs(spec)


@pytest.mark.parametrize("rate_place", ["entry", "shift"])
def test_rate_in_either_place(rate_place: str) -> None:
    """A null rate in the other place counts as absent."""
    nested, outer = ("g", None) if rate_place == "shift" else (None, "g")
    entry = {"coord_shift": _WIDE | {"rate": nested}, "apply_to": ["S"], "rate": outer}
    plain = {"coord_shift": _WIDE, "apply_to": ["S"], "rate": "g"}
    result, expected = normalize_rhs(_spec(entry)), normalize_rhs(_spec(plain))
    assert result.equations == expected.equations
    assert result.meta["transitions"] == expected.meta["transitions"]


@pytest.mark.parametrize(
    "changes",
    [
        {"coord_shift": {" age ": "y -> m"}},
        {"coord_shift": {"axis": " age ", "boundary": "stay"}},
        {"apply_to": ("S",)},
        {"catalysts": ({"state": "C", "order": 1},)},
    ],
)
def test_spaces_and_tuples(changes: dict[str, Any]) -> None:
    """Spaces around an axis name and tuples for lists do not matter."""
    plain = {
        key: list(value)
        if isinstance(value, tuple)
        else {
            k.strip(): v.strip() if isinstance(v, str) else v for k, v in value.items()
        }
        for key, value in changes.items()
    }
    entry = {"coord_shift": {"age": "y -> m"}, "apply_to": ["S"], "rate": "g"}
    result = normalize_rhs(_spec(entry | {"name": "n"} | changes))
    expected = normalize_rhs(_spec(entry | {"name": "n"} | plain))
    assert result.equations == expected.equations
    assert result.meta["transitions"] == expected.meta["transitions"]


def test_schema_forms_exclude_each_other() -> None:
    """A strict validator of the schema finds exactly one form for each entry."""
    schema = CoordShift.model_json_schema()
    wide, pair = schema["properties"]["coord_shift"]["oneOf"]
    assert wide == {"$ref": "#/$defs/AxisShift"}
    assert schema["$defs"]["AxisShift"]["required"] == ["axis", "boundary"]
    assert (pair["minProperties"], pair["maxProperties"]) == (1, 1)
    assert pair["additionalProperties"] == {"type": "string", "pattern": "->"}


def test_an_axis_may_be_called_axis() -> None:
    """The arrow tells a shift of the axis named ``axis`` from the wide form."""
    assert not is_axis_shift({"axis": "a -> b"})
    assert is_axis_shift({"axis": "age"})
    assert is_axis_shift(AxisShift(axis="age", boundary="stay"))


@pytest.mark.parametrize("shift", [{"age": "y -> m"}, _WIDE | {"rate": "g"}])
@pytest.mark.parametrize("catalysts", [None, "auto", [{"state": "C", "order": 2}]])
def test_round_trip(shift: dict[str, object], catalysts: object) -> None:
    """A dumped model validates to the same model, in Python and JSON form."""
    rate = None if "rate" in shift else "g"
    entry = {"apply_to": ["S"], "name": "n", "rate": rate, "catalysts": catalysts}
    model = CoordShift.model_validate({"coord_shift": shift} | entry)
    assert CoordShift.model_validate(model.model_dump()) == model
    assert CoordShift.model_validate_json(model.model_dump_json()) == model
