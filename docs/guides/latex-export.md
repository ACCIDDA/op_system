# Equation LaTeX export

`export_latex(compiled)` renders the compiler's typed equations, scalar aliases
and scalar observables in stable source order. The returned `LatexExport` contains
separate equation fragments, symbol bindings and declared scaling actions, plus
an assembled `latex` fragment and `StructuralModelIdentity`. Rendering does not
change the evaluator or choose parameter values. Explicit anchors already bound
in a gauge-fixed compiled artifact are substituted and recorded.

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
assert artifact.equations[0].name == "x"
assert artifact.equations[0].left.startswith(r"\frac{d x}")
assert next(item for item in artifact.symbols if item.name == "k").units == "1/day"
assert artifact.coordinate_definitions == artifact.gauge_anchors == ()
```

The [reference field tables](../api-reference/latex.md#equation-export-record-fields)
describe every field in the three returned record types.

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
`scale: log`. Natural rendering remains the default. Request the declared view
explicitly:

```python
transformed = export_latex(model, coordinates="declared", coordinate_symbols={"x": "z"})
assert transformed.coordinate_system == "declared"
assert transformed.coordinate_definitions == (r"z=\ln\left(x\right),\quad x>0",)
```

For a selected positive state, the artifact declares its logarithm and renders
the chain rule: the corresponding derivative is the physical RHS divided by that
state, with every selected state replaced by the exponential of its coordinate.
Identity-coordinate equations, scalar aliases and scalar observables receive the
same substitution. The default coordinate symbol is `\ell` indexed by the
physical state symbol; `coordinate_symbols` can override selected expanded scalar
names. Empty, unknown or colliding bindings fail. The domain is strictly positive; it does not guarantee a trajectory remains positive:
no clamp, floor or extension to zero is implied. Rendering is a mathematical
expression, not a recommendation to evaluate an uncancelled quotient numerically
at extreme values. The native coordinate evaluator retains its own numerical
implementation and domain flags.

Declared log export currently supports scalar state declarations. Selected
axis-indexed states fail explicitly; their natural-coordinate export remains
available. Mixed identity/log scalar systems are supported. This limitation is
separate from the numerical coordinate view, which supports shaped states.

For an artifact compiled with an explicit `gauge_fix`, equations and outputs are
rendered at those exact scalar anchors. `gauge_anchors` and the symbol table retain
the bound values; no gauge choice is inferred. These are representative equations:
use the compiled gauge map to encode an original state/parameter pair before
comparison with its evaluator. Gauge actions remain the original declared
scalings, not residual symmetries of the fixed equations or an identifiability
claim. The structural identity describes the compiled source; retain the complete
artifact, including coordinate and anchor declarations, to identify the rendered
view. Different coordinate choices need not have different source identities.

## Bounded rendering contract

The initial renderer supports arithmetic, powers, finite numeric literals and
`exp`, `log`, `sqrt`, `sin`, `cos`, `tanh` calls. It retains
operation grouping and performs no algebraic simplification. Constants already
inlined by normalization appear as literal values. Expanded state equations and
concrete point observations may use declared axes; compact reduction notation and
reduced/field observables are not yet supported.

Reserved `sources`/`couplings`/`constraints` blocks, operators, history, impulses,
shaped/time-varying inputs, unsupported
operations and shaped observable-only parameters fail explicitly. In particular,
exporting only a continuous RHS for a model with impulses would omit dynamics and
is rejected. The default limit is 128 state cells before lazy expansion, with
additional entry, tree-size and depth limits. Large structured models should use
[portable IR](portable-ir.md) until a compact rendering contract is implemented.

Required tests parse emitted arithmetic through SymPy's independent LaTeX grammar
and compare it with independent Hill/exponential equations and the native evaluator
at seeded positive points. Additional controls compare mixed log/identity and
explicitly anchored equations and outputs with the actual compiled coordinate
view. Both natural and transformed fragments compile in a minimal TeX document. The parser check removes only `\left`/`\right` sizing
commands before strict grammar validation. A minimal document also compiles with
`pdflatex -no-shell-escape` when TeX is available. Parser dependencies are confined
to development; LaTeX export adds no SymPy or TeX runtime dependency. These checks
qualify the stated syntax and fixtures, not every possible override or final
publication layout. No automatic long-equation line breaking is performed.

The new coordinate/anchor fields have constructor defaults. `LatexExport` remains
a named tuple, so its tuple-unpacking arity increases. Consumers should access
named attributes (for example `artifact.equations`) instead of positional
destructuring. Default natural exports retain their equation meanings and symbol
bindings; no coordinate conversion is performed unless requested.
