"""op_system._normalize_initial_state.

Initial-state normalization helpers for op_system RHS specs.

Handles the ``initial_state`` block: scalar string form, the structured
``{shaped, axes}`` form (``axes`` is optional), and literal numeric constants
(``C[loc]: 0.0``).
All public entry points remain in ``_normalize.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping as _MappingABC
from numbers import Real as _NumberABC
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

from op_system._errors import InvalidRhsSpecError
from op_system._templates import (
    PinnedToken,
    _apply_template_substitutions,
    _prepare_template_substitutions,
    build_axis_lookup,
    expand_selector,
    parse_selector,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_INITIAL_STATE_SHAPED_KEY = "shaped"
_INITIAL_STATE_SHAPED_AXES_KEY = "axes"
_INITIAL_STATE_SHAPED_ALLOWED_KEYS = frozenset((
    _INITIAL_STATE_SHAPED_KEY,
    _INITIAL_STATE_SHAPED_AXES_KEY,
))


# ---------------------------------------------------------------------------
# Implementation
# ---------------------------------------------------------------------------


def _axes_of_key(raw_key: str) -> list[str]:
    """Return the axes of an initial-state key, for an array that declares none.

    Raises:
        InvalidRhsSpecError: If the key has no axis, or selects one coordinate. The
            array could then have all coordinates of that axis or only this one.
    """
    _, tokens = parse_selector(raw_key)
    if not tokens:
        raise InvalidRhsSpecError(
            detail=(
                f"initial_state[{raw_key!r}] shaped entry needs a key with axes, such "
                "as 'S[age]'. The value of a state without axes is a parameter name"
            ),
        )
    if any(isinstance(token, PinnedToken) for token in tokens):
        raise InvalidRhsSpecError(
            detail=(
                f"initial_state[{raw_key!r}] shaped entry must set "
                f"{_INITIAL_STATE_SHAPED_AXES_KEY!r}, because its key selects a single "
                "coordinate"
            ),
        )
    return [token.axis for token in tokens]


def _normalize_shaped_initial_state_value(
    raw_val: Mapping[str, Any],
    *,
    raw_key: str,
    axis_lookup: dict[str, list[str]],
) -> tuple[str, tuple[str, ...]]:
    """Validate a shaped-initial-state value mapping.

    A shaped IC entry looks like::

        X[age, vax, loc, imm]:
          shaped: x_init
          axes: [age, vax, loc, imm]

    Without ``axes``, the array has the axes of the key, in its order.

    Returns:
        ``(name, axes_tuple)`` where ``axes_tuple`` preserves the user's
        declared axis order.

    Raises:
        InvalidRhsSpecError: If validation fails.
    """
    extra_keys = set(raw_val.keys()) - _INITIAL_STATE_SHAPED_ALLOWED_KEYS
    if extra_keys:
        raise InvalidRhsSpecError(
            detail=(
                f"initial_state[{raw_key!r}] shaped entry has unknown "
                f"keys {sorted(extra_keys)!r}; allowed keys are "
                f"{sorted(_INITIAL_STATE_SHAPED_ALLOWED_KEYS)!r}"
            ),
        )
    name_obj = raw_val.get(_INITIAL_STATE_SHAPED_KEY)
    if not isinstance(name_obj, str) or not name_obj.strip():
        raise InvalidRhsSpecError(
            detail=(
                f"initial_state[{raw_key!r}] shaped entry must set "
                f"{_INITIAL_STATE_SHAPED_KEY!r} to a non-empty string"
            ),
        )
    name = name_obj.strip()
    if not name.isidentifier():
        raise InvalidRhsSpecError(
            detail=(
                f"initial_state[{raw_key!r}] shaped name {name!r} is not "
                "a valid identifier"
            ),
        )
    axes_obj = raw_val.get(_INITIAL_STATE_SHAPED_AXES_KEY)
    if axes_obj is None:
        axes_obj = _axes_of_key(raw_key)
    if not isinstance(axes_obj, (list, tuple)) or not axes_obj:
        raise InvalidRhsSpecError(
            detail=(
                f"initial_state[{raw_key!r}] shaped entry must set "
                f"{_INITIAL_STATE_SHAPED_AXES_KEY!r} to a non-empty list "
                "of axis names"
            ),
        )
    axes_list: list[str] = []
    seen: set[str] = set()
    for ax in axes_obj:
        if not isinstance(ax, str) or not ax.strip():
            raise InvalidRhsSpecError(
                detail=(
                    f"initial_state[{raw_key!r}] shaped axes must be non-empty strings"
                ),
            )
        ax_s = ax.strip()
        if ax_s in seen:
            raise InvalidRhsSpecError(
                detail=(
                    f"initial_state[{raw_key!r}] shaped axes contain duplicate {ax_s!r}"
                ),
            )
        if ax_s not in axis_lookup:
            raise InvalidRhsSpecError(
                detail=(
                    f"initial_state[{raw_key!r}] shaped axis {ax_s!r} not "
                    "defined in spec axes"
                ),
            )
        seen.add(ax_s)
        axes_list.append(ax_s)
    return name, tuple(axes_list)


def _expand_literal_initial_state(
    raw_key: str,
    raw_val: _NumberABC,
    *,
    axis_lookup: dict[str, list[str]],
) -> dict[str, float]:
    """Expand a literal numeric initial-state entry over the key's cells.

    A literal IC entry gives every cell selected by the key the same constant::

        C[loc, vax, age]: 0.0

    Returns:
        Mapping from each expanded state name to the value as a ``float``.

    Raises:
        InvalidRhsSpecError: If the value is a boolean or not a finite number.
    """
    try:
        value = math.nan if isinstance(raw_val, bool) else float(raw_val)
    except OverflowError:
        value = math.nan
    if not math.isfinite(value):
        raise InvalidRhsSpecError(
            detail=(
                f"initial_state[{raw_key!r}] literal value {raw_val!r} must be "
                "a finite real number (booleans are not numbers here)"
            ),
        )
    results = expand_selector(
        raw_key,
        axis_lookup=axis_lookup,
        context=f"initial_state key {raw_key!r}",
    )
    return {expanded_key: value for expanded_key, _assignment in results}


def _expand_initial_state_templates(
    initial_state_raw: Mapping[str, Any] | None,
    *,
    axes: list[dict[str, Any]],
    template_map: Mapping[str, list[tuple[str, dict[str, str]]]],
) -> dict[str, Any] | None:
    """Expand a templated initial_state mapping into concrete state→entry pairs.

    Returns:
        Expanded ``dict[str, str | dict[str, Any]]`` mapping, or ``None``
        if *initial_state_raw* is ``None``.

    Raises:
        InvalidRhsSpecError: If validation fails.
    """
    if initial_state_raw is None:
        return None

    axis_lookup = build_axis_lookup(axes)
    result: dict[str, Any] = {}
    expanded_keys: list[str] = []
    prepared = _prepare_template_substitutions(template_map, shaped={})

    for raw_key, raw_val in initial_state_raw.items():
        if isinstance(raw_val, _NumberABC):
            literals = _expand_literal_initial_state(
                raw_key, raw_val, axis_lookup=axis_lookup
            )
            expanded_keys.extend(literals)
            result.update(literals)
            continue

        if isinstance(raw_val, _MappingABC):
            shaped_name, shaped_axes = _normalize_shaped_initial_state_value(
                raw_val,
                raw_key=raw_key,
                axis_lookup=axis_lookup,
            )
            results = expand_selector(
                raw_key,
                axis_lookup=axis_lookup,
                context=f"initial_state key {raw_key!r}",
            )
            for expanded_key, assignment in results:
                missing = [ax for ax in shaped_axes if ax not in assignment]
                if missing:
                    raise InvalidRhsSpecError(
                        detail=(
                            f"initial_state[{raw_key!r}] shaped axes "
                            f"{missing!r} are not bound by the LHS "
                            "selector (each shaped axis must appear as a "
                            "wildcard or pinned coord on the key)"
                        ),
                    )
                expanded_keys.append(expanded_key)
                result[expanded_key] = {
                    "shaped": shaped_name,
                    "axes": shaped_axes,
                    "coords": {ax: assignment[ax] for ax in shaped_axes},
                }
            continue

        val_s = str(raw_val).strip()
        if not val_s:
            raise InvalidRhsSpecError(
                detail=f"initial_state[{raw_key!r}] must be a non-empty string",
            )
        results = expand_selector(
            raw_key,
            axis_lookup=axis_lookup,
            context=f"initial_state key {raw_key!r}",
        )
        for expanded_key, assignment in results:
            expanded_keys.append(expanded_key)
            result[expanded_key] = _apply_template_substitutions(
                val_s,
                assignment=assignment,
                template_map=template_map,
                _prepared=prepared,
            )

    if len(expanded_keys) != len(set(expanded_keys)):
        raise InvalidRhsSpecError(
            detail="expanded initial_state keys contain duplicates"
        )

    return result


def _maybe_attach_initial_state(
    meta: dict[str, Any],
    initial_state_raw: Mapping[str, Any] | None,
    *,
    axes: list[dict[str, Any]],
    template_map: Mapping[str, list[tuple[str, dict[str, str]]]],
) -> None:
    """Expand *initial_state_raw* and attach it to *meta* when present."""
    expanded = _expand_initial_state_templates(
        initial_state_raw,
        axes=axes,
        template_map=template_map,
    )
    if expanded is not None:
        meta["initial_state"] = expanded
