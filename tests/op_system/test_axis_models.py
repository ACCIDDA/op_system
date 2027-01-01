"""The axis models hold the same rules that normalization applies."""

from __future__ import annotations

from enum import Enum
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from op_system import normalize_rhs
from op_system._axes import _normalize_axes
from op_system._axis_models import AXIS_ADAPTER, CategoricalAxis, ContinuousAxis
from op_system._errors import InvalidRhsSpecError


@pytest.mark.parametrize(
    ("raw", "model"),
    [
        ({"name": "age", "coords": ["y", "o"]}, CategoricalAxis),
        ({"name": "age", "type": " Ordinal ", "coords": ["y", "o"]}, CategoricalAxis),
        ({"name": "x", "type": "continuous", "coords": [0, 1]}, ContinuousAxis),
    ],
)
def test_declared_type_selects_the_model(raw: dict[str, object], model: type) -> None:
    """Categorical is the default and covers ordinal axes."""
    assert isinstance(AXIS_ADAPTER.validate_python(raw), model)


def test_every_invalid_field_is_reported_at_once() -> None:
    """A single error names each invalid field."""
    axis = {
        "name": "x",
        "type": "continuous",
        "domain": {"lb": "0", "ub": 1},
        "size": 1,
        "spacing": "cubic",
        "units": "",
    }
    with pytest.raises(InvalidRhsSpecError) as caught:
        _normalize_axes([axis])
    detail = caught.value.detail or ""
    assert detail.split("; ") == [
        "axes[0].units must be a non-empty string",
        "axes[0].domain.lb must be a number",
        "axes[0].size must be >= 2",
        "axes[0].spacing must be one of ['geom', 'linear', 'log']",
    ]


@pytest.mark.parametrize(
    ("axis", "detail"),
    [
        ({"name": "a", "coords": ["u", "u"]}, "axes[0].coords must be unique"),
        ({"name": "a"}, "axes[0] categorical requires coords"),
        ({"coords": ["u"]}, "axes[0].name must be a non-empty string"),
        ({"name": "a", "coords": ["u", 2]}, "axes[0].coords[1] must be a non-empty"),
        ({"name": "a", "type": "grid"}, "axes[0].type must be 'categorical'"),
        ({"name": "a", "type": "continuous", "domain": [0, 1], "size": 3}, "a mapping"),
        (
            {
                "name": "x",
                "type": "continuous",
                "domain": {"lb": 1, "ub": 1},
                "size": 3,
            },
            "axes[0].domain.ub must be greater than lb",
        ),
        (
            {"name": "a", "coords": ["u"], "measure": {"kind": "cell", "weights": []}},
            "axis measure weights must match the coordinate count",
        ),
        (
            {"name": "a", "coords": ["u"], "measure": "cell"},
            "axis measure must contain",
        ),
        (
            {"name": "a", "coords": ["u"], "measure": {"kind": "counting", 1: 2}},
            "axis measure must contain",
        ),
        (
            {"name": "x", "type": "continuous", "coords": [0, 10**400]},
            "axes[0].coords[1] must fit in a 64-bit float",
        ),
        (
            {
                "name": "x",
                "type": "continuous",
                "domain": {"lb": float("nan"), "ub": -1},
                "size": 3,
                "spacing": "log",
            },
            "axes[0] log/geom spacing requires positive lb/ub",
        ),
    ],
)
def test_errors_name_the_field(axis: dict[str, object], detail: str) -> None:
    """Messages keep the path form used for the rest of the specification."""
    with pytest.raises(InvalidRhsSpecError) as caught:
        _normalize_axes([axis])
    assert detail in (caught.value.detail or "")


@pytest.mark.parametrize("extra", [{}, {"zz": 1}])
def test_domain_must_be_a_dict(extra: dict[str, int]) -> None:
    """Other mappings are rejected, together with any other invalid field."""
    domain = MappingProxyType({"lb": 0, "ub": 1, **extra})
    axis = {"name": "x", "type": "continuous", "domain": domain, "size": 1}
    with pytest.raises(InvalidRhsSpecError) as caught:
        _normalize_axes([axis])
    assert (caught.value.detail or "").split("; ") == [
        "axes[0].domain must be a mapping",
        "axes[0].size must be >= 2",
    ]


def test_enum_labels_keep_their_established_names() -> None:
    """Coordinates use ``str(label)``, so existing state names do not change."""

    class Age(str, Enum):  # ruff: ignore[replace-str-enum]
        YOUNG = "young"

    assert _normalize_axes([{"name": "age", "coords": [Age.YOUNG]}])[0]["coords"] == [
        "Age.YOUNG"
    ]


def test_axis_models_reject_unknown_fields() -> None:
    """The models are strict; normalization only warns about unknown keys."""
    raw = {"name": "a", "coords": ["u"], "colour": "red"}
    with pytest.raises(ValidationError, match="colour"):
        AXIS_ADAPTER.validate_python(raw)
    assert _normalize_axes([raw])[0]["size"] == 1


def test_generated_and_listed_grids_agree_through_normalize_rhs() -> None:
    """A generated grid gives the same metadata as listing its coordinates."""

    def meta(axis: dict[str, object]) -> dict[str, object]:
        spec = {
            "kind": "expr",
            "axes": [{"name": "x", "type": "continuous", **axis}],
            "state": ["u[x]"],
            "equations": {"u[x]": "-u[x]"},
        }
        return dict(normalize_rhs(spec).meta["axes"][0])

    generated = meta({"domain": {"lb": 1, "ub": 100}, "size": 3, "spacing": "log"})
    listed = meta({"coords": [1.0, 10.0, 100.0]})
    assert generated["coords"] == pytest.approx(listed["coords"])
    assert generated["deltas"] == pytest.approx(listed["deltas"])
