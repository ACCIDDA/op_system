# Equation LaTeX export

`export_latex(compiled)` renders the compiler's typed equations, scalar aliases
and scalar observables in stable source order. The returned `LatexExport` contains
separate equation fragments, symbol bindings and declared scaling actions, plus
an assembled `latex` fragment and `StructuralModelIdentity`. Rendering does not
change the evaluator or bind parameter values.

```python
from op_system import compile_spec, export_latex

model = compile_spec({
    "state": ["x", "y"],
    "aliases": {"flux": "k*x**2/(q**2+x**2)"},
    "equations": {"x": "-flux", "y": "flux"},
    "parameters": {"k": {"units": "1/day", "description": "transfer rate"}},
    "state_metadata": {"x": {"units": "items", "scale": "log"}},
    "observables": {"total": {"expr": "x+y"}},
})
artifact = export_latex(model, symbols={"q": "K_{1}"})
assert artifact.coordinate_system == "natural"
assert artifact.model.digest in artifact.latex
assert artifact.equations[0].kind == "state"
```

Include `artifact.latex` in a document using `amsmath`. The fragment has one
`aligned` equation per state, alias and observable, followed by declared positive
scaling actions when present and a symbol table. Units/descriptions are literal
escaped annotations, without dimensional verification. A caller can instead
select individual `LatexEquation.left` and `.right` fragments or format the
immutable `LatexSymbol` records in a venue's own table style.

Default indexed symbols use the source template's coordinate assignments, not a
guess from the mangled scalar identifier. State annotations come from the
corresponding base declaration. Overrides may select an exact expanded name or
a state base, and observable-only scalar parameters also receive bindings and
annotations. Time overrides apply to both the derivative denominator and RHS.
Unknown, empty or duplicate bindings fail. Override values are trusted LaTeX math
fragments; the renderer does not sanitize caller-provided LaTeX commands.

## Coordinate and scaling scope

The primary compiled RHS uses natural state coordinates even when a state declares
`scale: log`. The symbol record retains that declaration, but this export does not
silently replace the equations with a log-coordinate view. Use the explicit
coordinate-view API for numerical integration in log coordinates. Gauge actions
are rendered from declared generators with their exponents; they do not assert
identifiability or establish a new symbolic proof. Gauge-fixed quotient equations
and transformed-coordinate rendering remain separate follow-up work.

## Bounded rendering contract

The initial renderer supports arithmetic, powers, finite numeric literals and
`exp`, `log`, `sqrt`, `sin`, `cos`, `tanh` calls. It retains
operation grouping and performs no algebraic simplification. Constants already
inlined by normalization appear as literal values. Expanded state equations and
concrete point observations may use declared axes; compact reduction notation and
reduced/field observables are not yet supported.

Reserved `sources`/`couplings`/`constraints` blocks, operators, history, impulses,
gauge fixing, shaped/time-varying inputs, unsupported
operations and shaped observable-only parameters fail explicitly. In particular,
exporting only a continuous RHS for a model with impulses would omit dynamics and
is rejected. The default limit is 128 state cells before lazy expansion, with
additional entry, tree-size and depth limits. Large structured models should use
[portable IR](portable-ir.md) until a compact rendering contract is implemented.

Required tests parse emitted arithmetic through SymPy's independent LaTeX grammar
and compare it with independent Hill/exponential equations and the native evaluator
at seeded positive points. The parser check removes only `\left`/`\right` sizing
commands before strict grammar validation. A minimal document also compiles with
`pdflatex -no-shell-escape` when TeX is available. Parser dependencies are confined
to development; LaTeX export adds no SymPy or TeX runtime dependency. These checks
qualify the stated syntax and fixtures, not every possible override or final
publication layout. No automatic long-equation line breaking is performed.
