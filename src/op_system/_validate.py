"""op_system._validate — structured validation of RHS specifications.

``validate_spec`` runs normalization, compilation, and vectorization and
returns a ``ValidationReport`` instead of raising, so tools can report every
problem at once. When a state template fails to vectorize it also reports the
distinct expression shapes among that template's cells, which is what the
vectorizer needs to be identical: a template whose cells have different
shapes (for example, only some coordinates receive a pinned transition)
cannot be compiled on the vectorized path.

The cost summary counts the drivers of compile time: expanded states and
coordinate-pinned transitions.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping as _MappingABC
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from op_system._errors import UnsupportedFeatureError
from op_system._gauge_analysis import _gauge_summary
from op_system._spec_keys import find_unknown_keys
from op_system.models import as_mapping

if TYPE_CHECKING:
    from collections.abc import Mapping

    from op_system.models import ExprSpec, TransitionsSpec
    from op_system.specs import NormalizedRhs

_STAGES = ("normalize", "compile", "vectorize")


@dataclass(frozen=True)
class ShapeGroup:
    """Cells of one state template that share an expression shape."""

    cells: int
    example_cell: str
    example_expression: str


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating one op_system specification.

    Attributes:
        stages: ``"passed"``, ``"failed"``, or ``"skipped"`` for normalize,
            compile, and vectorize.
        errors: Error messages from the failed stage.
        cost: Compile-cost drivers (expanded states, templates, transitions,
            coordinate-pinned transitions, operators).
        parameters: Parameters the spec consumes, mapped to their declared
            axes (empty tuple for scalars); operator parameters use
            ``kernel.param_axes`` when declared.
        gauges: Optional reported scaling counts and finite-probe scope.
            Does not establish identifiable dimensions.
        shape_groups: When vectorization fails, the templates whose cells
            have more than one expression shape, with each distinct shape's
            count and an example cell. Empty otherwise, because comparing
            every cell's expanded equation is slow on large specs.
        warnings: Keys the specification contains but op_system does not recognize,
            usually misspellings. They do not affect ``ok``.
    """

    stages: dict[str, str]
    errors: list[str] = field(default_factory=list)
    cost: dict[str, int] = field(default_factory=dict)
    parameters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    shape_groups: dict[str, list[ShapeGroup]] = field(default_factory=dict)

    gauges: dict[str, object] | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether every stage passed."""
        return all(status == "passed" for status in self.stages.values())


class _ShapeNormalizer(ast.NodeTransformer):
    """Replace cell-specific names and numeric literals with placeholders."""

    def visit_Name(self, node: ast.Name) -> ast.AST:  # ruff: ignore[no-self-use]
        if "__" in node.id:
            return ast.copy_location(
                ast.Name(id=node.id.split("__")[0] + "[cell]"), node
            )
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:  # ruff: ignore[no-self-use]
        if isinstance(node.value, (int, float)):
            return ast.copy_location(ast.Constant(value=0), node)
        return node


def _shape_signature(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return f"<unparsed> {expression}"
    return ast.dump(_ShapeNormalizer().visit(tree))


def _shape_groups(rhs: NormalizedRhs) -> dict[str, list[ShapeGroup]]:
    by_template: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for name, expression in zip(rhs.state_names, rhs.equations, strict=True):
        if "__" not in name:
            continue
        base = name.split("__")[0]
        signature = _shape_signature(str(expression))
        by_template.setdefault(base, {}).setdefault(signature, []).append((
            name,
            str(expression),
        ))
    groups: dict[str, list[ShapeGroup]] = {}
    for base, signatures in by_template.items():
        if len(signatures) < 2:
            continue
        groups[base] = sorted(
            (
                ShapeGroup(
                    cells=len(members),
                    example_cell=members[0][0],
                    example_expression=members[0][1],
                )
                for members in signatures.values()
            ),
            key=lambda group: -group.cells,
        )
    return groups


def _cost(spec: Mapping[str, Any], rhs: NormalizedRhs | None) -> dict[str, int]:
    transitions = spec.get("transitions") or []
    pinned = sum(
        1
        for t in transitions
        if isinstance(t, _MappingABC)
        and any("=" in str(t.get(side, "")) for side in ("from", "to"))
    )
    routing = sum(
        1
        for t in transitions
        if isinstance(t, _MappingABC)
        and any(":" in str(t.get(side) or "") for side in ("from", "to"))
    )
    cost = {
        "transitions": len(transitions),
        "coordinate_pinned_transitions": pinned,
        "routing_transitions": routing,
        "operators": len(spec.get("operators") or []),
    }
    if rhs is not None:
        cost["expanded_states"] = len(rhs.state_names)
        cost["state_templates"] = len({name.split("__")[0] for name in rhs.state_names})
    return cost


def _parameters(rhs: NormalizedRhs) -> dict[str, tuple[str, ...]]:
    parameters: dict[str, tuple[str, ...]] = dict.fromkeys(rhs.param_names, ())
    for name, axes in rhs.meta.get("shaped_params") or ():
        parameters[str(name)] = tuple(axes)
    for name, axes in rhs.meta.get("time_varying_params") or ():
        parameters[str(name)] = tuple(axes)
    for op in rhs.meta.get("operators") or ():
        if not isinstance(op, _MappingABC):
            continue
        for key in ("velocity", "rate"):
            value = op.get(key)
            if isinstance(value, str) and value.isidentifier():
                parameters.setdefault(value, ())
        kernel = op.get("kernel")
        if not isinstance(kernel, _MappingABC):
            continue
        declared = kernel.get("param_axes")
        declared = declared if isinstance(declared, _MappingABC) else {}
        params = kernel.get("params")
        for value in (params or {}).values() if isinstance(params, _MappingABC) else ():
            if isinstance(value, str) and value.isidentifier():
                parameters[value] = tuple(
                    declared.get(value, parameters.get(value, ()))
                )
    # Coordinate masks are synthesized by normalization, not supplied.
    return {k: v for k, v in parameters.items() if not k.startswith("__op_system_")}


def validate_spec(
    spec: Mapping[str, Any] | ExprSpec | TransitionsSpec,
    *,
    detect_gauges: bool = False,
    gauge_fix: Mapping[str, float] | None = None,
) -> ValidationReport:
    """Validate an op_system specification without raising.

    Args:
        spec: A raw RHS specification mapping, or its typed form.
        detect_gauges: Opt in to conservative structural scaling detection.
        gauge_fix: Optional positive scalar anchors for the reported action.

    Returns:
        A report with per-stage status, error messages, compile-cost drivers,
        consumed parameters, and expression-shape groups for templates whose
        cells differ.
    """
    from op_system import compile_rhs  # ruff: ignore[import-outside-top-level]
    from op_system._normalize import _normalize_rhs  # ruff: ignore[import-outside-top-level]

    stages = dict.fromkeys(_STAGES, "skipped")
    spec = as_mapping(spec)
    unknown = find_unknown_keys(spec)
    try:
        rhs = _normalize_rhs(spec)
    except Exception as exc:  # ruff: ignore[blind-except] - reported, not raised
        stages["normalize"] = "failed"
        return ValidationReport(
            stages=stages,
            errors=[str(exc)],
            cost=_cost(spec, None),
            warnings=unknown,
        )
    stages["normalize"] = "passed"
    report_kwargs: dict[str, Any] = {
        "cost": _cost(spec, rhs),
        "parameters": _parameters(rhs),
        "warnings": unknown,
    }
    try:
        compiled = compile_rhs(rhs, detect_gauges=detect_gauges, gauge_fix=gauge_fix)
    except UnsupportedFeatureError as exc:
        vectorize = "vectorized eval path" in str(exc)
        stages["compile"] = "passed" if vectorize else "failed"
        stages["vectorize"] = "failed" if vectorize else "skipped"
        if vectorize:
            report_kwargs["shape_groups"] = _shape_groups(rhs)
        return ValidationReport(stages=stages, errors=[str(exc)], **report_kwargs)
    except Exception as exc:  # ruff: ignore[blind-except]
        stages["compile"] = "failed"
        return ValidationReport(stages=stages, errors=[str(exc)], **report_kwargs)
    stages["compile"] = "passed"
    stages["vectorize"] = "passed"
    report_kwargs["gauges"] = _gauge_summary(compiled)
    if compiled.gauge_fix is not None:
        for name, _ in compiled.gauge_fix.fixed_values:
            report_kwargs["parameters"].pop(name, None)
    return ValidationReport(stages=stages, **report_kwargs)
