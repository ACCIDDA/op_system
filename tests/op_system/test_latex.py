"""Independent LaTeX parser and compilation checks for equation export."""

from __future__ import annotations

import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy  # type: ignore[import-untyped]
from sympy.parsing.latex import parse_latex  # type: ignore[import-untyped]

from op_system import compile_spec, export_latex

if TYPE_CHECKING:
    from pathlib import Path


def _model() -> dict[str, object]:
    return {
        "state": ["x", "y"],
        "aliases": {"h": "k*x**2/(q**2+x**2)"},
        "equations": {"x": "-h", "y": "h-np.exp(-y)"},
        "parameters": {"k": {"units": "1/day", "description": "rate & scale"}},
        "state_metadata": {"x": {"units": "items", "scale": "log"}},
        "observables": {"z": {"expr": "x+y", "description": "total_%"}},
    }


def test_independent_parser_matches_numeric_rhs_at_seeded_points() -> None:
    """An external grammar recovers Hill and exponential right-hand sides."""
    compiled = compile_spec(_model())
    artifact = export_latex(compiled)
    # SymPy's strict ANTLR boundary check skips sizing commands before its first
    # grammar token. Remove only these presentation commands, preserving grouping.
    expressions = [
        parse_latex(eq.right.replace(r"\left", "").replace(r"\right", ""), strict=True)
        for eq in artifact.equations[:2]
    ]
    x, y, k, q = sympy.symbols("x y k q")
    evaluate = sympy.lambdify((x, y, k, q), expressions, "numpy")
    rng = np.random.default_rng(671)
    for state_x, state_y, rate, half in rng.uniform(0.2, 2, size=(12, 4)):
        actual = evaluate(state_x, state_y, rate, half)
        flux = rate * state_x**2 / (half**2 + state_x**2)
        expected = [-flux, flux - np.exp(-state_y)]
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(
            actual,
            compiled.eval_fn(0.4, np.asarray([state_x, state_y]), k=rate, q=half),
            rtol=2e-14,
            atol=2e-14,
        )
    assert artifact == export_latex(compiled)
    assert artifact.coordinate_system == "natural"
    assert next(item for item in artifact.symbols if item.name == "x").scale == "log"
    assert artifact.model.digest in artifact.latex
    assert r"rate \& scale" in artifact.latex
    assert r"total\_\%" in artifact.latex
    assert [(eq.kind, eq.name) for eq in artifact.equations] == [
        ("state", "x"),
        ("state", "y"),
        ("alias", "h"),
        ("observable", "z"),
    ]


def test_overrides_do_not_modify_model_and_collisions_are_rejected() -> None:
    """Only the symbol binding changes; source identity and numeric kernels remain."""
    compiled = compile_spec(_model())
    default = export_latex(compiled)
    custom = export_latex(compiled, symbols={"q": "K_{1}"})
    assert custom.model == default.model
    assert "K_{1}" in custom.latex
    for overrides in ({"absent": "a"}, {"q": ""}, {"q": "x"}):
        with pytest.raises(ValueError, match="LaTeX"):
            export_latex(compiled, symbols=overrides)
    with pytest.raises(ValueError, match="state limit"):
        export_latex(compiled, max_states=1)


def test_unimplemented_contributions_fail_instead_of_disappearing() -> None:
    """Omitting impulses would silently render a different model."""
    compiled = compile_spec({
        "state": ["x"],
        "equations": {"x": "-k*x"},
        "impulses": [
            {
                "time": 0.5,
                "updates": [{"target": "x", "operation": "set", "expr": "2*x"}],
            }
        ],
    })
    with pytest.raises(NotImplementedError, match="impulses"):
        export_latex(compiled)


def test_minimal_document_compiles_with_escaped_annotations(tmp_path: Path) -> None:
    """Source-matched output compiles without shell escape or external inputs."""
    latex = shutil.which("pdflatex")
    if latex is None:
        pytest.skip("Optional TeX executable; independent parser remains required")
    fragment = export_latex(compile_spec(_model())).latex
    indexed = compile_spec({
        "axes": [{"name": "group", "coords": ["a", "b"]}],
        "state": ["x[group]"],
        "equations": {"x[group]": "-k*x[group]"},
    })
    fragment += export_latex(indexed, symbols={"x": "X_{0}"}).latex
    document = (
        r"\documentclass{article}\usepackage{amsmath}\begin{document}"
        + fragment
        + r"\end{document}"
    )
    (tmp_path / "equations.tex").write_text(document, encoding="utf-8")
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [
            latex,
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


def test_time_and_observable_only_parameter_bindings_are_complete() -> None:
    """The same time binding appears on both sides; output-only gain is declared."""
    compiled = compile_spec({
        "state": ["x"],
        "equations": {"x": "t-k*x"},
        "parameters": {"q": {"units": "items", "description": "observation gain"}},
        "observables": {"y": {"expr": "q*x"}},
    })
    artifact = export_latex(compiled, symbols={"t": r"\tau", "q": "Q"})
    assert r"{d \tau}" in artifact.equations[0].left
    assert r"\tau" in artifact.equations[0].right
    assert "Q" in artifact.equations[1].right
    assert next(item for item in artifact.symbols if item.name == "q").units == "items"


def test_indexed_symbols_use_source_layout_and_retain_base_metadata() -> None:
    """Both state equations and point observations use the same concrete symbol."""
    model = compile_spec({
        "axes": [{"name": "group", "coords": ["a", "b"]}],
        "state": ["x[group]"],
        "equations": {"x[group]": "-k*x[group]"},
        "state_metadata": {"x": {"units": "items"}},
        "observables": {"y": {"expr": "x['a']"}},
    })
    artifact = export_latex(model, symbols={"x": "X"})
    states = [item for item in artifact.symbols if item.kind == "state"]
    assert [(item.symbol, item.units) for item in states] == [
        (r"{X}_{\mathrm{group=a}}", "items"),
        (r"{X}_{\mathrm{group=b}}", "items"),
    ]
    assert artifact.equations[-1].right == states[0].symbol


def test_declared_scaling_actions_preserve_sign_and_generator() -> None:
    """Gauge declarations remain actions, with natural equations unchanged."""
    model = compile_spec({
        "state": ["x"],
        "equations": {"x": "-k*x"},
        "gauges": [{"name": "amplitude", "states": {"x": -1}}],
    })
    artifact = export_latex(model)
    assert artifact.gauge_actions == (r"x\mapsto \lambda_{\mathrm{amplitude}}^{-1.0}x",)
    assert artifact.coordinate_system == "natural"
    assert artifact.equations[0].left == r"\frac{d x}{d t}"


@pytest.mark.parametrize(
    "expression",
    [
        "x+2",
        "x-2",
        "2*x",
        "x/2",
        "x**2",
        "-x",
        "+x",
        "1e-9*x",
        "np.exp(x)",
        "np.log(x)",
        "np.sqrt(x)",
        "np.sin(x)",
        "np.cos(x)",
        "np.tanh(x)",
    ],
)
def test_supported_expression_grammar_roundtrips(expression: str) -> None:
    """Each advertised operation parses independently and matches native values."""
    compiled = compile_spec({"state": ["x"], "equations": {"x": expression}})
    right = export_latex(compiled).equations[0].right
    parsed = parse_latex(
        right.replace(r"\left", "").replace(r"\right", ""), strict=True
    )
    evaluate = sympy.lambdify(sympy.Symbol("x"), sympy.simplify(parsed), "numpy")
    for value in [0.25, 0.7, 1.3]:
        np.testing.assert_allclose(
            evaluate(value),
            compiled.eval_fn(0.0, np.asarray([value]))[0],
            rtol=1e-13,
            atol=1e-15,
        )


def test_shaped_observable_only_parameter_is_refused() -> None:
    """A shaped gain must not be mistaken for a scalar symbol binding."""
    model = compile_spec({
        "axes": [{"name": "group", "coords": ["a", "b"]}],
        "state": ["x[group]"],
        "equations": {"x[group]": "-k*x[group]"},
        "observables": {"y": {"expr": "gain[group]*x[group]", "axes": ["group"]}},
    })
    with pytest.raises(NotImplementedError, match="scalar unreduced"):
        export_latex(model)


@pytest.mark.parametrize("block", ["sources", "couplings", "constraints"])
def test_reserved_model_blocks_are_not_silently_omitted(block: str) -> None:
    """Even an empty reserved declaration prevents an apparently complete export."""
    spec: dict[str, object] = {"state": ["x"], "equations": {"x": "-k*x"}, block: {}}
    with pytest.raises(NotImplementedError, match="reserved model blocks"):
        export_latex(compile_spec(spec))
