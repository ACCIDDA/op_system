"""op_system._model_tools.

Shared pieces of the Pydantic models for specification blocks: field
validators, and the conversion of Pydantic errors to ``InvalidRhsSpecError``
messages that name the place in the specification.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, NoReturn

from pydantic import BaseModel, BeforeValidator
from pydantic_core import PydanticCustomError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import ValidationError


def fail(message: str, *, field: str = "") -> NoReturn:
    """Reject a block by a rule over several fields.

    Args:
        message: The rule that does not hold.
        field: Field to report, or empty for the block as a whole.

    Raises:
        PydanticCustomError: Always.
    """
    context = {"message": message, "field": field}
    error_type = "block_rule"
    # Pydantic fills the template from the context.
    template = "{message}"  # ruff: ignore[missing-f-string-syntax]
    raise PydanticCustomError(error_type, template, context)


def text(value: object) -> str:
    """Validate and strip a non-empty string.

    Returns:
        The stripped string.

    Raises:
        ValueError: If ``value`` is not a non-empty string.

    Examples:
        >>> text(" age ")
        'age'
    """
    if not isinstance(value, str) or not value.strip():
        msg = "must be a non-empty string"
        raise ValueError(msg)
    return value.strip()


def count_from_two(value: object) -> int:
    """Validate an integer of at least 2, also when written as ``5.0``.

    Returns:
        The integer.

    Raises:
        ValueError: If ``value`` is not an integer, or is less than 2.

    Examples:
        >>> count_from_two(5.0)
        5
    """
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or (isinstance(value, float) and not value.is_integer())
    ):
        msg = "must be an integer >= 2"
        raise ValueError(msg)
    if value < 2:
        msg = "must be >= 2"
        raise ValueError(msg)
    return int(value)


Text = Annotated[str, BeforeValidator(text)]
CountFromTwo = Annotated[int, BeforeValidator(count_from_two)]


def mapping_of(model: type[BaseModel]) -> BeforeValidator:
    """Accept only a dictionary or an instance of ``model``.

    Pydantic alone also accepts other mappings and words its errors for models.

    Returns:
        A validator to place in front of a field of type ``model``.
    """

    def check(value: object) -> object:
        if not isinstance(value, (dict, model)):
            msg = "must be a mapping"
            raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
        return value

    return BeforeValidator(check)


def known_fields(value: object, model: type[BaseModel]) -> object:
    """Keep the keys that a model reads.

    ``op_system._spec_keys`` reports the other keys as warnings, while the
    models reject them.

    Returns:
        A new dictionary, or ``value`` itself if it is not a dictionary.
    """
    if not isinstance(value, dict):
        return value
    names = [
        str(field.validation_alias or name)
        for name, field in model.model_fields.items()
    ]
    return {name: value[name] for name in names if name in value}


#: Tags of the block models' unions. Error places leave them out.
UNION_TAGS = frozenset({
    "<AdvectionOperator>",
    "<AxisKernelOperator>",
    "<CustomOperator>",
    "<JumpIntegralOperator>",
    "<auto>",
    "<axis>",
    "<continuous>",
    "<expr>",
    "<flow>",
    "<list>",
    "<named>",
    "<pair>",
    "<shift>",
    "<transitions>",
})


def error_text(
    error: ValidationError,
    *,
    where: str,
    missing: Mapping[tuple[str, ...], str],
) -> str:
    """Render Pydantic errors in the package's ``axes[0].field`` form.

    Args:
        error: Error raised by a block model.
        where: Place of the block in the specification, such as ``axes[0]``, or empty
            for the specification itself.
        missing: Reason to report for a required field, by its names without
            list positions.

    Returns:
        Every failed rule, separated by semicolons.
    """
    messages: list[str] = []
    for item in error.errors(include_url=False):
        loc = [part for part in item["loc"] if part not in UNION_TAGS]
        path = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in loc)
        path = f"{where}{path}".removeprefix(".") or "specification"
        if item["type"] == "missing":
            names = tuple(part for part in loc if isinstance(part, str))
            messages.append(f"{path} {missing.get(names, 'is required')}")
            continue
        if item["type"] in {"extra_forbidden", "invalid_key"}:
            messages.append(f"{path} is not a known field")
            continue
        # Rules over several fields carry the field that they are about.
        field = item.get("ctx", {}).get("field")
        if field:
            path += f".{field}"
        reason = str(item["msg"]).removeprefix("Value error, ")
        messages.append(f"{path} {reason}")
    return "; ".join(messages)
