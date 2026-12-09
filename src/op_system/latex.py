"""Deterministic bounded equation rendering from compiler-owned typed IR.

The artifact describes the natural-coordinate continuous RHS, not a numerical
solve, a proof, dimensional verification or an inferred coordinate transform.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

from ._ir import Apply, Expr, Literal, Subscript, Sym, walk
from .identity import StructuralModelIdentity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .compile import CompiledRhs

_TEXT_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "_": r"\_",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "$": r"\$",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}
_FUNCTIONS = {
    "np.exp": r"\exp",
    "np.log": r"\ln",
    "np.sin": r"\sin",
    "np.cos": r"\cos",
    "np.tanh": r"\tanh",
}


class LatexEquation(NamedTuple):
    """One equation with separate fragments for independent parser checks."""

    name: str
    kind: str
    left: str
    right: str


class LatexSymbol(NamedTuple):
    """One stable symbol binding with annotations, without unit verification."""

    name: str
    symbol: str
    kind: str
    units: str | None = None
    description: str | None = None
    scale: str | None = None


class LatexExport(NamedTuple):
    """Rendered natural equations, declarations and source identity.

    ``latex`` is a LaTeX fragment requiring amsmath. User symbol overrides are
    trusted math fragments. Metadata text is escaped; no package imports, bound
    parameters, timestamp or fitted values are added to the source identity.
    """

    model: StructuralModelIdentity
    equations: tuple[LatexEquation, ...]
    symbols: tuple[LatexSymbol, ...]
    gauge_actions: tuple[str, ...]
    latex: str
    coordinate_system: str = "natural"


def _text(value: str) -> str:
    """Escape annotations as literal LaTeX text.

    Returns:
        Escaped text without executable annotation interpolation.
    """
    return "".join(_TEXT_ESCAPES.get(char, char) for char in value)


def _name(name: str) -> str:
    """Render a default name and concrete index without interpreting LaTeX.

    Returns:
        A stable math fragment.
    """
    if len(name) == 1 and name.isascii() and name.isalpha():
        return name
    if "[" in name and name.endswith("]"):
        base, indices = name[:-1].split("[", 1)
        return _name(base) + r"_{\mathrm{" + _text(indices) + "}}"
    return r"\mathrm{" + _text(name) + "}"


def _number(value: float) -> str:
    """Render a finite numeric literal including scientific notation.

    Returns:
        Numeric math fragment.

    Raises:
        ValueError: The number is nonfinite.
    """
    if not math.isfinite(value):
        msg = "LaTeX export requires finite numeric literals"
        raise ValueError(msg)
    text = repr(value)
    if "e" in text:
        mantissa, exponent = text.split("e")
        return mantissa + r"\times 10^{" + str(int(exponent)) + "}"
    return text


def _render(expr: Expr, symbols: Mapping[str, str], depth: int = 0) -> str:
    """Render a bounded typed tree, rejecting unsupported semantics.

    Returns:
        Math fragment preserving operation grouping.

    Raises:
        ValueError: Tree depth is excessive.
        NotImplementedError: An operation or literal lacks a rendering contract.
    """
    if depth > 64:
        msg = "LaTeX expression exceeds the depth limit"
        raise ValueError(msg)
    if isinstance(expr, Literal) and type(expr.value) in {int, float}:
        return _number(expr.value)  # type: ignore[arg-type]
    if isinstance(expr, Sym):
        if expr.name not in symbols:
            msg = f"LaTeX symbol has no binding: {expr.name}"
            raise NotImplementedError(msg)
        return symbols[expr.name]
    if isinstance(expr, Subscript):
        key = (
            expr.name
            + "["
            + ",".join(
                sorted(
                    index.axis + "=" + index.coord
                    if index.coord is not None
                    else index.axis
                    for index in expr.indices
                )
            )
            + "]"
        )
        if key not in symbols:
            msg = "LaTeX indexed reference has no concrete state binding"
            raise NotImplementedError(msg)
        return symbols[key]
    if not isinstance(expr, Apply):
        msg = "LaTeX export does not yet render compact reductions/history"
        raise NotImplementedError(msg)
    args = tuple(_render(arg, symbols, depth + 1) for arg in expr.args)
    return _apply(expr.op, args)


def _apply(op: str, args: tuple[str, ...]) -> str:
    """Render the supported function/operator arities.

    Returns:
        Math fragment with grouping retained.

    Raises:
        NotImplementedError: Operation or arity has no rendering contract.
    """
    if op in {"neg", "pos"} and len(args) == 1:
        return ("-" if op == "neg" else "+") + r"\left(" + args[0] + r"\right)"
    if op in {"+", "-", "*", "/", "pow"} and len(args) == 2:
        return _binary(op, args[0], args[1])
    if op in _FUNCTIONS and len(args) == 1:
        return _FUNCTIONS[op] + r"\left(" + args[0] + r"\right)"
    if op == "np.sqrt" and len(args) == 1:
        return r"\sqrt{" + args[0] + "}"
    msg = f"Unsupported LaTeX operation: {op}"
    raise NotImplementedError(msg)


def _binary(op: str, left: str, right: str) -> str:
    """Render a binary operation with explicit precedence.

    Returns:
        Math fragment preserving operand order and parentheses.
    """
    if op == "/":
        return r"\frac{" + left + "}{" + right + "}"
    if op == "pow":
        return r"\left(" + left + r"\right)^{" + right + "}"
    operator = r"\cdot " if op == "*" else op
    return r"\left(" + left + operator + right + r"\right)"


def _sources(
    compiled: CompiledRhs, max_states: int
) -> tuple[tuple[str, str, Expr], ...]:
    """Collect bounded expanded equations, aliases and scalar observables.

    Returns:
        Ordered name/kind/expression entries.

    Raises:
        ValueError: Size limit is invalid or exceeded.
        NotImplementedError: Complete natural-coordinate typed IR is unavailable.
    """
    if type(max_states) is not int or not 0 < len(compiled.state_names) <= max_states:
        msg = "LaTeX export state limit exceeded or invalid"
        raise ValueError(msg)
    rhs = compiled._rhs  # ruff: ignore[private-member-access]
    if rhs is None:
        msg = "LaTeX export requires retained compiler IR"
        raise NotImplementedError(msg)
    unsupported = (
        compiled.operators,
        compiled.history_requirements,
        compiled.impulses,
        compiled.gauge_fix is not None,
        any(key in rhs.meta for key in ("sources", "couplings", "constraints")),
    )
    if any(unsupported):
        msg = (
            "LaTeX export requires retained continuous natural IR without "
            "operators/history/impulses/gauge fixing/reserved model blocks"
        )
        raise NotImplementedError(msg)
    if rhs.shaped_params or rhs.time_varying_params:
        msg = "LaTeX export does not yet render shaped or time-varying inputs"
        raise NotImplementedError(msg)
    equations = tuple(rhs.equations_ir)
    if len(equations) != len(compiled.state_names) or any(
        expr is None for expr in equations
    ):
        msg = "LaTeX export requires complete expanded equation IR"
        raise NotImplementedError(msg)
    entries = [
        (name, "state", expr)
        for name, expr in zip(compiled.state_names, equations, strict=True)
        if expr is not None
    ]
    entries.extend((name, "alias", expr) for name, expr in rhs.aliases_ir.items())
    for observable in rhs.observables_ir:
        definition = observable.definition
        if (
            definition.axes
            or definition.reduction
            or observable.measures
            or any(axes for _, axes in observable.parameter_axes)
        ):
            msg = "LaTeX observable export requires scalar unreduced outputs"
            raise NotImplementedError(msg)
        entries.append((definition.name, "observable", observable.expression))
    if len(entries) > 1024:
        msg = "LaTeX export entry limit exceeded"
        raise ValueError(msg)
    _check_budget(tuple(expr for _, _, expr in entries))
    return tuple(entries)


def _check_budget(expressions: tuple[Expr, ...]) -> None:
    """Bound total emitted tree size independently of depth.

    Raises:
        ValueError: Expression budget is exceeded.
    """
    count = 0
    for expression in expressions:
        for _ in walk(expression):
            count += 1
            if count > 20000:
                msg = "LaTeX export expression budget exceeded"
                raise ValueError(msg)


def _layout(
    compiled: CompiledRhs,
) -> dict[str, tuple[str, tuple[tuple[str, str], ...]]]:
    """Map expanded state names to declared coordinate assignments.

    Returns:
        Source-based layout; never guesses axes from mangled identifiers.
    """
    rhs = compiled._rhs  # ruff: ignore[private-member-access]
    if rhs is None:
        return {}
    return {
        name: (template.base, tuple(assignment.items()))
        for template in rhs.state_templates
        for name, assignment in zip(
            template.expanded_names, template.coord_assignments, strict=True
        )
    }


def _indexed_symbol(base: str, coords: tuple[tuple[str, str], ...]) -> str:
    """Attach explicit coordinate labels to a bound base symbol.

    Returns:
        Math fragment with escaped coordinate text.
    """
    if not coords:
        return base
    label = ",".join(axis + "=" + coord for axis, coord in coords)
    return "{" + base + "}" + r"_{\mathrm{" + _text(label) + "}}"


def _symbols(
    compiled: CompiledRhs,
    entries: tuple[tuple[str, str, Expr], ...],
    overrides: Mapping[str, str],
) -> tuple[LatexSymbol, ...]:
    """Detach symbol bindings and optional scientific annotations.

    Returns:
        Ordered unique symbol table.

    Raises:
        ValueError: Overrides are unknown, empty or collide.
    """
    kinds = dict.fromkeys(compiled.param_names, "parameter")
    kinds.update({name: kind for name, kind, _ in entries})
    for observable in compiled.observables.values():
        for name, _ in observable.parameter_shapes:
            kinds.setdefault(name, "parameter")
    kinds["t"] = "time"
    layout = _layout(compiled)
    allowed = set(kinds) | {base for base, _ in layout.values()}
    if set(overrides) - allowed or any(
        not isinstance(value, str) or not value.strip() for value in overrides.values()
    ):
        msg = "LaTeX overrides must map known names to nonempty math fragments"
        raise ValueError(msg)
    result = []
    for name, kind in kinds.items():
        base, coords = layout.get(name, (name, ()))
        default = _indexed_symbol(overrides.get(base, _name(base)), coords)
        meta = (
            compiled.state_meta.get(name, compiled.state_meta.get(base))
            if kind == "state"
            else compiled.param_meta.get(name)
        )
        units = None if meta is None else meta.units
        description = None if meta is None else meta.description
        scale = getattr(meta, "scale", None)
        if kind == "observable":
            definition = compiled.observables[name].definition
            units, description = definition.units, definition.description
        result.append(
            LatexSymbol(
                name, overrides.get(name, default), kind, units, description, scale
            )
        )
    if len({entry.symbol for entry in result}) != len(result):
        msg = "LaTeX symbol bindings must be distinct"
        raise ValueError(msg)
    return tuple(result)


def export_latex(
    compiled: CompiledRhs,
    *,
    symbols: Mapping[str, str] | None = None,
    max_states: int = 128,
) -> LatexExport:
    """Render the compiled natural RHS and scalar outputs without simplification.

    Args:
        compiled: Unmodified compiler artifact with retained typed source.
        symbols: Trusted LaTeX math fragments overriding known names.
        max_states: Explicit bound before expanding lazy state equations.

    Returns:
        Deterministic source-bound equations, symbol table and declared scalings.
        State log annotations do not change the primary natural-coordinate RHS.

    Invalid bounds, literals or overrides raise ValueError. Unsupported model
    contributions raise NotImplementedError rather than being omitted.

    Examples:
        >>> from op_system import compile_spec
        >>> model = compile_spec({"state": ["x"], "equations": {"x": "-k*x"}})
        >>> artifact = export_latex(model)
        >>> artifact.coordinate_system
        'natural'
        >>> artifact.equations[0].name
        'x'
    """
    entries = _sources(compiled, max_states)
    table = _symbols(compiled, entries, {} if symbols is None else symbols)
    bindings = {item.name: item.symbol for item in table}
    for name, (base, coords) in _layout(compiled).items():
        if coords:
            key = (
                base
                + "["
                + ",".join(sorted(axis + "=" + coord for axis, coord in coords))
                + "]"
            )
            bindings[key] = bindings[name]
    equations = tuple(
        LatexEquation(
            name,
            kind,
            (
                r"\frac{d " + bindings[name] + "}{d " + bindings["t"] + "}"
                if kind == "state"
                else bindings[name]
            ),
            _render(expr, bindings),
        )
        for name, kind, expr in entries
    )
    actions = []
    if compiled.gauges is not None:
        for gauge in compiled.gauges.declared:
            for name, exponent in (*gauge.states, *gauge.parameters):
                symbol = bindings.get(name, (symbols or {}).get(name, _name(name)))
                actions.append(
                    symbol
                    + r"\mapsto \lambda_{\mathrm{"
                    + _text(gauge.name)
                    + "}}^{"
                    + _number(exponent)
                    + "}"
                    + symbol
                )
    model = StructuralModelIdentity.from_compiled(compiled)
    rows = [equation.left + " &= " + equation.right for equation in equations]
    fragment = (
        "% "
        + model.digest
        + "\n% Natural coordinates; declared log views are separate.\n"
    )
    fragment += (
        "\\[\n\\begin{aligned}\n" + " \\\\\n".join(rows) + "\n\\end{aligned}\n\\]\n"
    )
    if actions:
        fragment += (
            "% Declared positive scaling actions, not an identifiability claim.\n"
        )
        fragment += r"\[" + r",\quad ".join(actions) + "\\]\n"
    fragment += "\\begin{tabular}{llll}\nSymbol & Kind & Units & Description \\\\\n"
    for item in table:
        fragment += (
            "$"
            + item.symbol
            + "$ & "
            + _text(item.kind)
            + " & "
            + _text(item.units or "")
            + " & "
            + _text(item.description or "")
            + " \\\\\n"
        )
    fragment += "\\end{tabular}\n"
    return LatexExport(model, equations, table, tuple(actions), fragment)
