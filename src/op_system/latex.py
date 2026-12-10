"""Deterministic bounded equation rendering from compiler-owned typed IR.

The artifact describes bounded continuous equations in natural or explicitly
declared state coordinates, not a numerical solve, proof or inferred transform.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple
from typing import Literal as LiteralType

from ._ir import Apply, Expr, Literal, Subscript, Sym, substitute, walk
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
    """Rendered equations, explicit coordinate/anchor declarations and source identity.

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
    coordinate_definitions: tuple[str, ...] = ()
    gauge_anchors: tuple[str, ...] = ()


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
        any(key in rhs.meta for key in ("sources", "couplings", "constraints")),
    )
    if any(unsupported):
        msg = (
            "LaTeX export requires retained continuous natural IR without "
            "operators/history/impulses/reserved model blocks"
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
    if compiled.gauge_fix is not None:
        kinds.update(dict.fromkeys(dict(compiled.gauge_fix.fixed_values), "anchor"))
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


def _coordinate_entries(
    compiled: CompiledRhs,
    entries: tuple[tuple[str, str, Expr], ...],
    table: tuple[LatexSymbol, ...],
    coordinates: LiteralType["natural", "declared"],
    overrides: Mapping[str, str],
) -> tuple[
    tuple[tuple[str, str, Expr], ...],
    tuple[LatexSymbol, ...],
    dict[str, str],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Bind explicit log coordinates and gauge anchors in the retained typed DAG.

    Returns:
        Transformed entries, augmented symbols, derivative bindings and declarations.

    Raises:
        ValueError: The coordinate choice or coordinate symbol bindings are invalid.
    """
    if coordinates not in {"natural", "declared"}:
        msg = "LaTeX coordinates must be natural or declared"
        raise ValueError(msg)
    selected = (
        compiled.coordinate_view().log_indices if coordinates == "declared" else ()
    )
    names = tuple(compiled.state_names[i] for i in selected)
    if any(_layout(compiled).get(name, (name, ()))[1] for name in names):
        msg = "Declared log LaTeX export currently requires scalar state names"
        raise NotImplementedError(msg)
    if set(overrides) - set(names) or any(
        not isinstance(v, str) or not v.strip() for v in overrides.values()
    ):
        msg = "LaTeX coordinate overrides must name selected log states"
        raise ValueError(msg)
    bindings = {item.name: item.symbol for item in table}
    replacements: dict[str, Expr] = {}
    derivative, definitions, extra = {}, [], []
    occupied = {
        node.name
        for _, _, expr in entries
        for node in walk(expr)
        if isinstance(node, Sym)
    }
    occupied.update(bindings)
    for index, name in enumerate(names):
        internal = f"op_system_latex_coordinate_{index}"
        while internal in occupied:
            internal += "_"
        occupied.add(internal)
        symbol = overrides.get(name, r"\ell_{" + bindings[name] + "}")
        derivative[name] = symbol
        replacements[name] = Apply("np.exp", (Sym(internal),))
        extra.append(
            LatexSymbol(
                internal, symbol, "coordinate", description="log of positive " + name
            )
        )
        definitions.append(
            symbol
            + r"=\ln\left("
            + bindings[name]
            + r"\right),\quad "
            + bindings[name]
            + ">0"
        )
    anchors = []
    if compiled.gauge_fix is not None:
        for name, value in compiled.gauge_fix.fixed_values:
            replacements[name] = Literal(value)
            anchors.append(bindings[name] + "=" + _number(value))
    transformed = []
    for name, kind, expr in entries:
        current = (
            Apply("/", (expr, Sym(name)))
            if kind == "state" and name in derivative
            else expr
        )
        transformed.append((name, kind, substitute(current, replacements)))
    augmented = (*table, *extra)
    if len({item.symbol for item in augmented}) != len(augmented):
        msg = "LaTeX coordinate symbol bindings must be distinct"
        raise ValueError(msg)
    _check_budget(tuple(expr for _, _, expr in transformed))
    return tuple(transformed), augmented, derivative, tuple(definitions), tuple(anchors)


def export_latex(
    compiled: CompiledRhs,
    *,
    symbols: Mapping[str, str] | None = None,
    max_states: int = 128,
    coordinates: LiteralType["natural", "declared"] = "natural",
    coordinate_symbols: Mapping[str, str] | None = None,
) -> LatexExport:
    """Render bounded compiled equations and scalar outputs without simplification.

    Args:
        compiled: Compiler artifact with retained typed source and explicit anchors.
        symbols: Trusted LaTeX math fragments overriding known names.
        max_states: Explicit bound before expanding lazy state equations.
        coordinates: Natural state by default, or explicitly declared log view.
        coordinate_symbols: Trusted math fragments for selected log-state variables.

    Returns:
        Deterministic source-bound equations, symbol table and declared scalings.
        Natural coordinates are the default; declared log coordinates are opt-in.
        Compiled gauge anchors are substituted and stated, never inferred.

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
    entries, table, derivative, definitions, anchors = _coordinate_entries(
        compiled,
        entries,
        table,
        coordinates,
        {} if coordinate_symbols is None else coordinate_symbols,
    )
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
                r"\frac{d "
                + derivative.get(name, bindings[name])
                + "}{d "
                + bindings["t"]
                + "}"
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
        + (
            "\n% Natural coordinates; declared log views are separate.\n"
            if coordinates == "natural"
            else "\n% Declared state coordinates; positive log domain.\n"
        )
    )
    fragment += (
        "\\[\n\\begin{aligned}\n" + " \\\\\n".join(rows) + "\n\\end{aligned}\n\\]\n"
    )
    if definitions:
        fragment += "% Declared positive-state log coordinates.\n"
        fragment += r"\[" + r",\quad ".join(definitions) + "\\]\n"
    if anchors:
        fragment += "% Explicit compiled gauge anchors; representative equations.\n"
        fragment += r"\[" + r",\quad ".join(anchors) + "\\]\n"
    if actions:
        fragment += (
            "% Original natural-model scalings, not representative symmetries.\n"
            if anchors or definitions
            else "% Declared positive scaling actions, not an identifiability claim.\n"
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
    return LatexExport(
        model,
        equations,
        table,
        tuple(actions),
        fragment,
        coordinates,
        definitions,
        anchors,
    )
