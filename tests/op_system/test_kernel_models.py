"""The kernel model holds the same rules that normalization applies."""

from __future__ import annotations

import pytest

from op_system import normalize_rhs
from op_system._errors import InvalidRhsSpecError


def _spec(*kernels: object) -> dict[str, object]:
    return {
        "kind": "expr",
        "axes": [{"name": "x", "coords": ["u", "v"]}],
        "state": ["S"],
        "equations": {"S": "-S"},
        "kernels": list(kernels),
    }


GAUSSIAN = {"name": "K", "form": "gaussian", "params": {"scale": 1, "sigma": "s"}}


@pytest.mark.parametrize(
    ("kernel", "details"),
    [
        (
            {"form": "cubic", "axes": ["x", 3], "params": "s"},
            [
                "kernels[0].name must be a non-empty string",
                "kernels[0].axes[1] must be a non-empty string",
                "kernels[0].form 'cubic' is not supported",
                "kernels[0].params must be a mapping",
            ],
        ),
        (
            {"name": "K", "form": "gamma", "params": {"k": 1}},
            ["kernels[0].params missing required keys 'scale', 'theta'"],
        ),
        (
            {"name": "K", "params": {}},
            ["kernels[0].form is required when value is not provided"],
        ),
        (GAUSSIAN | {"axes": ["y"]}, ["kernels[0] references unknown axis 'y'"]),
    ],
)
def test_errors_list_every_invalid_field(
    kernel: dict[str, object], details: list[str]
) -> None:
    """Each problem names its field in the specification."""
    with pytest.raises(InvalidRhsSpecError) as caught:
        normalize_rhs(_spec(kernel))
    assert (caught.value.detail or "").split("; ") == details


def test_kernel_names_are_unique() -> None:
    """Uniqueness is checked across the block, after each kernel is valid."""
    with pytest.raises(InvalidRhsSpecError, match="duplicate kernel name: 'K'"):
        normalize_rhs(_spec(GAUSSIAN, GAUSSIAN | {"name": " K "}))


def test_valid_kernels_keep_their_metadata() -> None:
    """An explicit value makes the form and its parameters optional."""
    params = {"scale": 1, "sigma": "s"}
    spec = _spec(
        GAUSSIAN | {"form": " Gaussian ", "axes": ("x",), "params": params},
        {"name": "V", "value": 0.5, "kind": " Table "},
    )
    first, second = normalize_rhs(spec).meta["kernels"]
    assert first == {
        "name": "K",
        "kind": "analytic",
        "form": "gaussian",
        "axes": ("x",),
        "params": params,
    }
    assert second == {
        "name": "V",
        "kind": "table",
        "form": "custom_value",
        "value": 0.5,
    }
