"""Independent parsing of explicit coordinate and anchored representative equations."""

from __future__ import annotations

import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest
import sympy  # type: ignore[import-untyped]
from sympy.parsing.latex import parse_latex  # type: ignore[import-untyped]

from op_system import compile_spec, export_latex

if TYPE_CHECKING:
    from pathlib import Path


def _spec() -> dict[str, Any]:
    return {
        "state": ["x", "y"],
        "state_metadata": {"x": {"scale": "log"}},
        "equations": {"x": "r*x*(1-x/K)", "y": "-b*y"},
        "observables": {"h": {"expr": "c*x+y"}},
        "gauges": [
            {"name": "amplitude", "states": {"x": 1}, "parameters": {"K": 1, "c": -1}}
        ],
    }


@pytest.mark.parametrize("anchor", [None, 2.0, 3.0])
@pytest.mark.parametrize("coordinates", ["natural", "declared"])
def test_parser_matches_native_coordinate_view_and_observation(
    anchor: float | None, coordinates: Literal["natural", "declared"]
) -> None:
    """Chain-rule equations and anchored outputs agree at independent seeded points."""
    model = compile_spec(_spec(), gauge_fix=None if anchor is None else {"K": anchor})
    artifact = export_latex(
        model,
        coordinates=coordinates,
        coordinate_symbols={"x": "z"} if coordinates == "declared" else None,
    )
    parsed = [
        parse_latex(eq.right.replace(r"\left", "").replace(r"\right", ""), strict=True)
        for eq in artifact.equations
    ]
    variables = sympy.symbols("x y z r K b c")
    evaluate = sympy.lambdify(variables, parsed, "numpy")
    view = model.coordinate_view()
    for x, y, rate, capacity, decay, gain in np.random.default_rng(712).uniform(
        0.2, 2, (12, 6)
    ):
        natural = np.array([x, y])
        state = view.encode(natural) if coordinates == "declared" else natural
        params = {"r": rate, "b": decay}
        if anchor is None:
            params["K"] = capacity
        expected = (view.eval_fn if coordinates == "declared" else model.eval_fn)(
            0, state, **params
        )
        actual = evaluate(x, y, np.log(x), rate, capacity, decay, gain)
        np.testing.assert_allclose(actual[:2], expected, rtol=2e-13, atol=2e-13)
        observable = (
            view.observables if coordinates == "declared" else model.observables
        )["h"]
        assert actual[2] == pytest.approx(observable.eval_fn(0, state, c=gain))
    assert artifact == export_latex(
        model,
        coordinates=coordinates,
        coordinate_symbols={"x": "z"} if coordinates == "declared" else None,
    )
    assert artifact.coordinate_system == coordinates
    assert bool(artifact.gauge_anchors) == (anchor is not None)
    if coordinates == "declared":
        assert artifact.equations[0].left == r"\frac{d z}{d t}"
        assert artifact.coordinate_definitions == (r"z=\ln\left(x\right),\quad x>0",)
    if anchor is not None:
        assert str(anchor) in artifact.gauge_anchors[0]
        assert all(sympy.Symbol("K") not in expr.free_symbols for expr in parsed)
        assert not any(
            symbol.kind == "parameter" and symbol.name == "K"
            for symbol in artifact.symbols
        )


def test_coordinate_binding_refusals_and_explicit_indexed_limit() -> None:
    """Refuse ambiguous bindings and unsupported indexed log transformations."""
    model = compile_spec(_spec())
    options: dict[str, Any]
    for options in (
        {"coordinates": "absent"},
        {"coordinate_symbols": {"x": "z"}},
        {"coordinates": "declared", "coordinate_symbols": {"x": "y"}},
        {"coordinates": "declared", "coordinate_symbols": {"y": "z"}},
    ):
        with pytest.raises(ValueError, match="LaTeX"):
            export_latex(model, **options)
    indexed = compile_spec({
        "axes": [{"name": "group", "coords": ["a", "b"]}],
        "state": ["x[group]"],
        "equations": {"x[group]": "-k*x[group]"},
        "state_metadata": {"x": {"scale": "log"}},
    })
    with pytest.raises(NotImplementedError, match="scalar state"):
        export_latex(indexed, coordinates="declared")
    assert export_latex(indexed).coordinate_system == "natural"


def test_transformed_and_anchored_tex_compiles(tmp_path: Path) -> None:
    """The actual coordinate and representative declarations compile in amsmath."""
    executable = shutil.which("pdflatex")
    if executable is None:
        pytest.skip("Optional TeX executable; independent parser remains required")
    model = compile_spec(_spec(), gauge_fix={"K": 2.0})
    artifact = export_latex(
        model, coordinates="declared", coordinate_symbols={"x": "z"}, symbols={"K": "Q"}
    )
    assert artifact.gauge_anchors == ("Q=2.0",)
    (tmp_path / "equations.tex").write_text(
        r"\documentclass{article}\usepackage{amsmath}\begin{document}"
        + artifact.latex
        + r"\end{document}"
    )
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [
            executable,
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "equations.tex",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )


def test_alias_and_anchor_in_observable_follow_same_coordinate_substitution() -> None:
    """Alias definitions and invariant outputs use the same positive-state map."""
    spec = _spec()
    spec["aliases"] = {"flux": spec["equations"]["x"]}
    spec["equations"]["x"] = "flux"
    spec["observables"] = {"h": {"expr": "x/K"}}
    spec["gauges"][0]["parameters"] = {"K": 1}
    model = compile_spec(spec, gauge_fix={"K": 2.0})
    artifact = export_latex(
        model, coordinates="declared", coordinate_symbols={"x": "z"}
    )
    expressions = {
        eq.name: parse_latex(
            eq.right.replace(r"\left", "").replace(r"\right", ""), strict=True
        )
        for eq in artifact.equations
    }
    z, r, b, y = sympy.symbols("z r b y")
    evaluate = sympy.lambdify((z, r, b, y), list(expressions.values()), "numpy")
    for log_x, rate, decay, state_y in np.random.default_rng(416).uniform(
        0.2, 1, (8, 4)
    ):
        values = dict(
            zip(expressions, evaluate(log_x, rate, decay, state_y), strict=True)
        )
        x = np.exp(log_x)
        expected_flux = rate * x * (1 - x / 2)
        assert values["flux"] == pytest.approx(expected_flux)
        assert values["x"] == pytest.approx(expected_flux / x)
        assert values["h"] == pytest.approx(x / 2)
        assert values["h"] == pytest.approx(
            model.observables["h"].eval_fn(0, np.array([x, state_y]))
        )
    assert all(
        sympy.Symbol("K") not in expr.free_symbols for expr in expressions.values()
    )
