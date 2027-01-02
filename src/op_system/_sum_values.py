"""op_system._sum_values.

Read the plain variable of a sum as the value of the coordinate.

In ``integrate_over(W[z:v] * v, z=v)`` the plain ``v`` is the value of the continuous
axis ``z`` at the summed cell. It is rewritten as a reference to an array with these
values, which normalization supplies, so that all later steps see an ordinary array.
Coordinates of other axes are labels without a value.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any

from op_system._errors import InvalidExpressionError, InvalidRhsSpecError
from op_system._ir import (
    _HELPER_HISTORY_OPS,
    _HELPER_REDUCE_OPS,
    Apply,
    HistoryOp,
    Reduce,
    Sym,
    parse_expr_to_ir,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, MutableMapping, Sequence

    from op_system._ir import Expr

_PREFIX = "__op_system_coord__"
# Options of history operators whose plain value is the name of something.
_NAMED_OPTIONS = frozenset({"kernel", "interpolation", "history_axis"})


def coordinate_array_axis(name: str) -> str | None:
    """Return the axis whose values the array ``name`` has, if it is such an array."""
    return name.removeprefix(_PREFIX) if name.startswith(_PREFIX) else None


class CoordinateValues:
    """Rewrite plain sum variables, and collect the arrays that this needs."""

    def __init__(self, axes: Sequence[Mapping[str, Any]]) -> None:
        """Read the declared axes."""
        self._axes = {str(axis.get("name")): axis for axis in axes}
        self._used: dict[str, None] = {}

    @property
    def axes(self) -> dict[str, tuple[str, ...]]:
        """Axes of each array that the rewritten expressions use."""
        return {f"{_PREFIX}{axis}": (axis,) for axis in self._used}

    @property
    def values(self) -> dict[str, tuple[float, ...]]:
        """Values of each array that the rewritten expressions use."""
        return {
            f"{_PREFIX}{axis}": tuple(float(c) for c in self._axes[axis]["coords"])
            for axis in self._used
        }

    def rewrite_mapping(
        self, mapping: MutableMapping[str, Any] | None, *, where: str
    ) -> None:
        """Rewrite every expression in ``mapping`` in place."""
        for key, value in (mapping or {}).items():
            if isinstance(value, str):
                changed = self.rewrite(value, where=f"{where}[{key!r}]")
                if changed is not value:
                    mapping[key] = changed  # type: ignore[index]

    def rewrite(self, expression: str, *, where: str) -> str:
        """Write plain sum variables in ``expression`` as array references.

        Returns:
            The new expression, or ``expression`` itself if it has none.

        Raises:
            InvalidRhsSpecError: If the axis of such a variable has no values.
        """
        if not any(op in expression for op in _HELPER_REDUCE_OPS):
            return expression
        source = expression.strip()
        try:
            parsed = parse_expr_to_ir(source, lower_helpers=True)
        except InvalidExpressionError:
            # The place that reads the expression reports the error.
            return expression
        # A later step reports an axis that is not declared.
        found = [pair for pair in _plain_variables(parsed, {}) if pair[0] in self._axes]
        if not found:
            return expression
        for axis, variable in found:
            kind = str(self._axes[axis].get("type", "categorical"))
            if kind != "continuous":
                raise InvalidRhsSpecError(
                    detail=(
                        f"{where}: {variable!r} is the variable of a sum over {axis!r} "
                        "and cannot be used as a number, because the coordinates of "
                        f"this axis ({kind}) are labels. If {variable!r} is a "
                        "parameter, give the sum another variable"
                    )
                )
            self._used.setdefault(axis)
        lines = [line.encode() for line in source.split("\n")]
        tree = ast.parse(source, mode="eval")
        names = sorted(
            (item for item in _plain_names(tree.body, {}) if item[1] in self._axes),
            key=lambda item: (item[0].lineno, item[0].col_offset),
            reverse=True,
        )
        for node, axis in names:
            line = lines[node.lineno - 1]
            end = node.end_col_offset
            reference = f"{_PREFIX}{axis}[{axis}:{node.id}]".encode()
            lines[node.lineno - 1] = line[: node.col_offset] + reference + line[end:]
        return b"\n".join(lines).decode()


def _plain_variables(expr: Expr, scope: Mapping[str, str]) -> Iterator[tuple[str, str]]:
    """Yield the axis and name of each plain sum variable in ``expr``."""
    if isinstance(expr, Sym):
        if expr.name in scope:
            yield scope[expr.name], expr.name
    elif isinstance(expr, Apply):
        for arg in expr.args:
            yield from _plain_variables(arg, scope)
    elif isinstance(expr, HistoryOp):
        yield from _plain_variables(expr.body, scope)
        for name, value in expr.options:
            if _is_expression(name, value):
                yield from _plain_variables(value, scope)
    elif isinstance(expr, Reduce):
        own = {variable: axis for axis, variable in expr.bindings}
        yield from _plain_variables(expr.body, {**scope, **own})


def _is_expression(option: str | None, value: Expr | ast.expr) -> bool:
    """Tell whether an option of a history operator has a value, unlike a name.

    Returns:
        False for ``kernel=gamma`` or ``history_axis=a``, also if this is the name of
        the variable of a sum.
    """
    return option not in _NAMED_OPTIONS or not isinstance(value, Sym | ast.Name)


def _plain_names(
    node: ast.expr, scope: Mapping[str, str]
) -> Iterator[tuple[ast.Name, str]]:
    """Yield the same names as :func:`_plain_variables`, with their place."""
    if isinstance(node, ast.Name) and node.id in scope:
        yield node, scope[node.id]
    if isinstance(node, ast.Call):
        scope = {**scope, **_own_variables(node)}
        children: list[ast.AST] = list(node.args)
        if isinstance(node.func, ast.Name) and node.func.id in _HELPER_HISTORY_OPS:
            children += [
                keyword.value
                for keyword in node.keywords
                if _is_expression(keyword.arg, keyword.value)
            ]
    elif isinstance(node, ast.Subscript):
        children = []
    else:
        children = list(ast.iter_child_nodes(node))
    for child in children:
        if isinstance(child, ast.expr):
            yield from _plain_names(child, scope)


def _own_variables(call: ast.Call) -> dict[str, str]:
    """Return the axis of each variable that ``call`` binds, if it is a sum."""
    if not isinstance(call.func, ast.Name) or call.func.id not in _HELPER_REDUCE_OPS:
        return {}
    own = {}
    for keyword in call.keywords:
        value = keyword.value
        if isinstance(value, ast.Compare):  # ``z=v in [0.0, 1.0]``
            value = value.left
        if keyword.arg in {None, "kernel"}:
            continue
        if isinstance(value, ast.Name):
            own[value.id] = str(keyword.arg)
        elif isinstance(value, ast.Constant) and isinstance(value.value, str):
            own[value.value] = str(keyword.arg)  # ``z="v"``
    return own
