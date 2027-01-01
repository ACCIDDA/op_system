"""op_system._spec_keys.

Find specification keys that op_system does not recognize.

An unrecognized key usually means a misspelling, which changes the model without an
error: ``impulse`` instead of ``impulses`` drops a scheduled event. Blocks that
already reject unknown fields while they are parsed (observables, impulses,
parameters, state metadata, gauges, sparse routing, axis measures and axis-wide
coordinate shifts) are not repeated here. Names inside kernel ``params`` and
keys that only another operator kind or transition form uses are not checked.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from difflib import get_close_matches
from typing import Any

_COMMON_KEYS = frozenset({
    "aliases",
    "axes",
    "chain",
    "constraints",
    "couplings",
    "default_state_axes",
    "factorize_axes",
    "gauges",
    "impulses",
    "initial_state",
    "kernels",
    "kind",
    "meta",
    "observables",
    "operators",
    "parameters",
    "sources",
    "state",
    "state_metadata",
    "time_axis",
    "time_interpolation",
})
_KIND_KEYS = {
    "expr": frozenset({"equations", "state_axes"}),
    "transitions": frozenset({"sparse_routing", "transitions"}),
}
# Normalization raises a specific error for these when they do not apply.
_SELF_REPORTED_KEYS = frozenset({"sparse_routing", "time_varying"})

_ENTRY_KEYS = {
    "axes": frozenset({
        "coords",
        "domain",
        "measure",
        "name",
        "size",
        "spacing",
        "type",
        "units",
    }),
    # ``to`` is the older spelling of ``exit: {to: ...}``.
    "chain": frozenset({
        "catalysts",
        "entry",
        "exit",
        "forward",
        "length",
        "name",
        "to",
    }),
    "kernels": frozenset({"axes", "form", "kind", "name", "params", "value"}),
    "operators": frozenset({
        "apply_to",
        "axis",
        "bc",
        "direction",
        "kernel",
        "kind",
        "name",
        "rate",
        "velocity",
    }),
    "transitions": frozenset({
        "apply_to",
        "catalysts",
        "coord_shift",
        "from",
        "name",
        "rate",
        "reactants",
        "to",
    }),
}
_NESTED_KEYS = {
    ("axes", "domain"): frozenset({"lb", "ub"}),
    ("chain", "entry"): frozenset({"catalysts", "from", "rate"}),
    ("chain", "exit"): frozenset({"rate", "to"}),
    ("operators", "kernel"): frozenset({"form", "param_axes", "params", "transfer"}),
}
_PRIVATE_PREFIX = "_op_system_"


class UnknownSpecKeyWarning(UserWarning):
    """A specification contains a key that op_system does not recognize.

    The key has no effect on the compiled equations, although extra operator
    keys remain in the normalized ``meta["operators"]``. A later release will raise
    ``InvalidRhsSpecError`` instead.
    """


def _describe_unknown(
    mapping: Mapping[Any, Any], known: frozenset[str], *, where: str
) -> list[str]:
    """Describe the unread keys of one mapping.

    Returns:
        One message per unread key, in declaration order.
    """
    messages = []
    for key in mapping:
        name = str(key)
        if name in known or name.startswith(_PRIVATE_PREFIX):
            continue
        close = get_close_matches(name, sorted(known), n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        messages.append(
            f"{where} has unknown key {name!r}, "
            f"which op_system does not recognize{hint}"
        )
    return messages


def _top_level_unknown(spec: Mapping[Any, Any], *, kind: str) -> list[str]:
    """Describe unread top-level keys, including blocks of the other kind.

    Returns:
        One message per unread key, in declaration order.
    """
    known = _COMMON_KEYS | _KIND_KEYS[kind] | _SELF_REPORTED_KEYS
    messages = []
    for key in spec:
        owner = next((k for k, keys in _KIND_KEYS.items() if key in keys), kind)
        if owner == kind or key in _SELF_REPORTED_KEYS:
            messages += _describe_unknown({key: None}, known, where="specification")
        else:
            messages.append(
                f"specification key {key!r} is ignored because it requires "
                f"kind {owner!r}, not {kind!r}"
            )
    return messages


def _entry_unknown(block: str, entry: object, *, where: str) -> list[str]:
    """Describe unread keys of one list entry and its nested mappings.

    Returns:
        One message per unread key.
    """
    if not isinstance(entry, Mapping):
        return []
    messages = _describe_unknown(entry, _ENTRY_KEYS[block], where=where)
    for (parent, field), known in _NESTED_KEYS.items():
        nested = entry.get(field) if parent == block else None
        if isinstance(nested, Mapping):
            messages += _describe_unknown(nested, known, where=f"{where}.{field}")
    return messages


def _block_entries(spec: Mapping[Any, Any], block: str) -> tuple[str, object]:
    """Find a list block where normalization reads it.

    Returns:
        The block's location and value; ``meta`` is the documented fallback for
        kernels and operators.
    """
    entries, meta = spec.get(block), spec.get("meta")
    if (
        block in {"kernels", "operators"}
        and isinstance(meta, Mapping)
        and (entries is None or (isinstance(entries, (list, tuple)) and not entries))
    ):
        return f"meta.{block}", meta.get(block)
    return block, entries


def spec_kind(spec: Mapping[Any, Any]) -> str:
    """Read the kind of a specification, or infer it from its blocks.

    Returns:
        The lower-case kind, which may be unsupported.

    Examples:
        >>> spec_kind({"transitions": []}), spec_kind({"equations": {}})
        ('transitions', 'expr')
    """
    if "kind" not in spec and "transitions" in spec and "equations" not in spec:
        return "transitions"
    return str(spec.get("kind", "expr")).strip().lower()


def find_unknown_keys(spec: object) -> list[str]:
    """Describe the keys of a raw specification that op_system does not recognize.

    Malformed blocks are skipped because normalization reports them.

    Args:
        spec: Raw RHS specification.

    Returns:
        One message per unread key, naming its location and a close valid key.
    """
    if not isinstance(spec, Mapping):
        return []
    kind = spec_kind(spec)
    if kind not in _KIND_KEYS:
        return []
    messages = _top_level_unknown(spec, kind=kind)
    for block in _ENTRY_KEYS:
        if block == "transitions" and kind != "transitions":
            continue
        where, entries = _block_entries(spec, block)
        if isinstance(entries, (list, tuple)):
            for index, entry in enumerate(entries):
                messages += _entry_unknown(block, entry, where=f"{where}[{index}]")
    return messages


def warn_unknown_keys(spec: object, *, stacklevel: int) -> None:
    """Warn once per unread key in a raw specification."""
    for message in find_unknown_keys(spec):
        warnings.warn(message, UnknownSpecKeyWarning, stacklevel=stacklevel + 1)
