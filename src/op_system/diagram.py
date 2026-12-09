"""Bounded compartment-flow diagrams from normalized declared transitions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

from ._diagram_compact import expand_compact
from ._errors import InvalidRhsSpecError, UnsupportedFeatureError
from .specs import TransitionsRhs

if TYPE_CHECKING:
    from .specs import NormalizedRhs


class DiagramTransition(NamedTuple):
    """One declared transition, including unnamed and source-only entries.

    A missing source denotes external input; a missing target denotes loss.
    Rate expressions are symbolic declarations. Ordinary transitions use a
    per-capita hazard multiplied by source population in the RHS; source-only
    transitions instead supply an absolute input flux.
    """

    source: str | None
    target: str | None
    rate: str
    name: str | None
    rate_kind: Literal["per_capita_hazard", "absolute_flux"]


class TransitionDiagram(NamedTuple):
    """Expanded states, declared edges and deterministic Graphviz DOT.

    structure_digest identifies only these graph records, not the complete
    model, evaluated aliases, bound parameters, a numerical solve or proof.
    """

    states: tuple[str, ...]
    transitions: tuple[DiagramTransition, ...]
    structure_digest: str
    dot: str


def export_transition_diagram(
    rhs: NormalizedRhs, *, max_states: int = 1000, max_transitions: int = 5000
) -> TransitionDiagram:
    """Render expanded declared transitions, including routing, shifts and chains.

    Edges show compartment flows, not dependencies on states mentioned in a rate.
    Labels retain symbolic hazard expressions, including aliases and shaped/time
    inputs. No template collapse or stochastic reaction interpretation is inferred.
    Unsupported additional dynamics are refused rather than silently omitted.

    Returns:
        Complete declared-transition graph and literal, escaped DOT labels.

    Raises:
        UnsupportedFeatureError: Explicit equations or additional dynamical blocks
            have no complete transition-diagram contract.
        InvalidRhsSpecError: Mutable normalized transition metadata is inconsistent.
        ValueError: A positive integer size bound is invalid or exceeded.
    """
    if not isinstance(rhs, TransitionsRhs):
        msg = "Transition diagrams require a normalized transitions specification"
        raise UnsupportedFeatureError(feature="transition_diagram", detail=msg)
    if any(
        rhs.meta.get(key)
        for key in (
            "operators",
            "sources",
            "couplings",
            "constraints",
            "op_system_impulses_ir",
            "op_system_may_have_history",
        )
    ):
        msg = (
            "Transition diagrams do not yet represent additional operators, "
            "history, impulses or reserved dynamics"
        )
        raise UnsupportedFeatureError(feature="transition_diagram", detail=msg)
    raw = rhs.meta.get("transitions")
    if not isinstance(raw, list):
        msg = "Normalized transition metadata is unavailable"
        raise InvalidRhsSpecError(detail=msg)
    for bound, size in (
        (max_states, len(rhs.state_names)),
        (max_transitions, len(raw)),
    ):
        if type(bound) is not int or bound < 1 or size > bound:
            msg = "Transition diagram size limit is invalid or exceeded"
            raise ValueError(msg)
    states = rhs.state_names
    if len(set(states)) != len(states):
        msg = "Diagram state names must be unique"
        raise InvalidRhsSpecError(detail=msg)
    known = set(states)
    transitions: list[DiagramTransition] = []
    for entry in raw:
        entries = (
            expand_compact(rhs, entry, max_transitions - len(transitions))
            if isinstance(entry, Mapping)
            and ("routing" in entry or "coord_shift" in entry)
            else [entry]
        )
        if len(transitions) + len(entries) > max_transitions:
            msg = "Transition diagram expanded size limit exceeded"
            raise ValueError(msg)
        transitions.extend(_transition(item, known) for item in entries)
    edges = tuple(transitions)
    payload = json.dumps(
        {"states": states, "transitions": edges}, sort_keys=True
    ).encode()
    return TransitionDiagram(
        states,
        edges,
        "sha256:" + hashlib.sha256(payload).hexdigest(),
        _dot(states, edges),
    )


def _transition(entry: object, known: set[str]) -> DiagramTransition:
    """Validate one normalized metadata edge before rendering literal labels.

    Returns:
        Checked edge preserving its normalized symbolic rate.

    Raises:
        InvalidRhsSpecError: Endpoints, rate or name are inconsistent.
        UnsupportedFeatureError: Compact routing/axis-shift metadata lacks
            expanded edges.
    """
    if not isinstance(entry, Mapping):
        msg = "Normalized diagram edge must be a mapping"
        raise InvalidRhsSpecError(detail=msg)
    if "routing" in entry or "coord_shift" in entry:
        msg = (
            "Compact routing and axis-wide coordinate shifts need a separate "
            "diagram expansion contract"
        )
        raise UnsupportedFeatureError(feature="transition_diagram", detail=msg)
    source, target, rate, name = (
        entry.get(key) for key in ("from", "to", "rate", "name")
    )
    endpoints = (source is None or (isinstance(source, str) and source in known)) and (
        (isinstance(target, str) and target in known)
        or (
            target is None and source is not None and entry.get("external_loss") is True
        )
    )
    if (
        not endpoints
        or not isinstance(rate, str)
        or not rate.strip()
        or (name is not None and not isinstance(name, str))
    ):
        msg = "Normalized diagram edge has an invalid endpoint, rate or name"
        raise InvalidRhsSpecError(detail=msg)
    return DiagramTransition(
        source,
        cast("str | None", target),
        rate,
        name,
        "absolute_flux" if source is None else "per_capita_hazard",
    )


def _dot(states: tuple[str, ...], edges: tuple[DiagramTransition, ...]) -> str:
    """Render escaped Graphviz DOT without interpreting any user-provided label.

    Returns:
        A complete deterministic DOT document.
    """
    identifiers = {name: f"n{i}" for i, name in enumerate(states)}
    lines = [
        "digraph compartment_flows {",
        "  rankdir=LR;",
        (
            '  label="Declared transitions; rates are per-capita hazards '
            'unless marked absolute flux";'
        ),
    ]
    for state, identifier in identifiers.items():
        lines.append(f"  {identifier} [label={json.dumps(state, ensure_ascii=False)}];")
    if any(edge.source is None for edge in edges):
        lines.append('  external [label="external input", shape=ellipse];')
    if any(edge.target is None for edge in edges):
        lines.append('  external_loss [label="external loss", shape=ellipse];')
    for edge in edges:
        source_id = "external" if edge.source is None else identifiers[edge.source]
        label = (f"{edge.name}: " if edge.name else "") + edge.rate
        if edge.source is None:
            label += " (absolute flux)"
        target_id = "external_loss" if edge.target is None else identifiers[edge.target]
        lines.append(
            f"  {source_id} -> {target_id} "
            f"[label={json.dumps(label, ensure_ascii=False)}];"
        )
    lines.append("}")
    return "\n".join(lines) + "\n"
