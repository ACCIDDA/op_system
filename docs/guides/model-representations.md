# One model, several representations

A change of coordinates changes the numbers an evaluator receives. A gauge choice
also selects a representative from a declared scaling orbit. Keep the physical
model, the coordinate view and the selected anchors explicit when comparing
rendered equations with numerical results.

The positive transfer model has physical equations

\[
\dot x=-r x,\qquad \dot y=r x,\qquad h=x/K.
\]

![Physical transfer diagram](../assets/model-representations-transfer.svg)

The [pointwise control receipt](../assets/model-representations-control.json) binds
the source and fixed identities used below.

Its diagram has a single edge from `x` to `y`, labelled by the per-capita hazard
`rate`. That edge describes physical transfer. Drawing the same arrow between
log coordinates would not describe a compartment-flow balance.

For `z_x=log(x)` and `z_y=log(y)`, both defined only for positive states,

\[
\dot z_x=-r,\qquad \dot z_y=r\exp(z_x-z_y),\qquad h=\exp(z_x)/K.
\]

For the declared scaling `(x,y,K) → (s x,s y,s K)`, with `s>0`, fixing `K=1`
uses the encoded states `u=x/K`, `v=y/K`. Their equations are

\[
\dot u=-r u,\qquad \dot v=r u,\qquad h=u.
\]

| View at `x=6`, `y=3`, `K=12`, `r=0.5` | State | Derivative | Output |
| --- | --- | --- | --- |
| Physical | `(6,3)` | `(-3,3)` | `0.5` |
| Log | `(log(6),log(3))` | `(-0.5,1)` | `0.5` |
| Gauge fixed | `(0.5,0.25)` | `(-0.25,0.25)` | `0.5` |

## Execute and retain the views

Run from a checkout containing this example, after `uv sync --dev`:

```sh
uv run --no-sync python examples/model_representations.py NEW
dot -Tsvg NEW/transfer.dot -o NEW/transfer.svg
```

The NumPy example checks the derivatives and invariant output against the table,
then saves natural, declared-log and anchored LaTeX fragments, physical DOT and
a JSON control receipt. It refuses an existing output directory. Graphviz is
needed only for the optional SVG command. This is a small CPU float64 pointwise
control, not a fitted model or a trajectory benchmark. Record the checkout commit
as well as the package version: development source can share a release version.

The receipt binds the complete compiled source with `StructuralModelIdentity`.
Coordinate selections and anchors remain in the individual artifacts. A diagram's
structure digest identifies its graph records, not the entire scientific model.
Positive input checks do not prove positivity along a trajectory, and equal
outputs at one point do not establish structural identifiability.

See [log coordinates](log-state-coordinates.md), [gauge maps](scaling-gauges.md),
[equation export](latex-export.md) and [diagram scope](transition-diagrams.md).
Use named attributes on `LatexExport`; newly defaulted fields preserve ordinary
construction but change positional unpacking arity.
