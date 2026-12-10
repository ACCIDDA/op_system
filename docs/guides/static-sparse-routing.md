# Static routing support

Compact routing normally accepts a dense matrix. An explicit `sparse_routing`
declaration instead binds an ordered support to an edge-value parameter:

```yaml
kind: transitions
axes:
  - {name: imm, coords: [a, b, c]}
state: ["X[imm]"]
transitions:
  - from: X[imm:i]
    to: X[imm:j]
    rate: K[imm:i,imm:j]
sparse_routing:
  K:
    indices: [imm, imm]
    edge_axis: edge
    support: [[a, b], [b, c], [c, a]]
```

Supply `K` with exact shape `(3,)`, in support order. The generated parameter-only
axis has labels `e0`, `e1`, `e2`; it does not add state dimensions. Leading axes
are retained, so `K[time,imm:i,imm:j]` becomes `K[time,edge]`. Runtime zero edge
values are valid. Support is structural metadata and contributes to model identity.
A dense matrix or column vector is refused even when its element count matches.
No runtime zeros determine support, and no supplied values are clipped.

The bounded contract requires a nonempty, unique support on one repeated
discrete (categorical or ordinal) axis, one linear matrix factor per routed transition, source then
target aliases, and coefficients with no references to the routed axis (including
inside reductions). A reduced coefficient involving that axis must be computed
separately and supplied as an independent parameter. Self edges
are retained: they cancel for transfers within one population but can transfer
between other pinned state coordinates. Nonlinear matrix expressions and matrix
reuse in aliases, observations, initial states, operators or kernels are refused.
Declare those models through the ordinary dense path instead.

The compiler lowers declared edges to coordinate-pinned transitions and uses
its existing mask/reduction machinery. Parameter storage is proportional to the
number of declared edges. This does not promise sparse-scatter execution or a
speedup: expanded masks and compiled graphs can still be costly. Measure setup,
compilation and repeated execution separately for the intended model/backend.

## Provider

Configure `SparseTableParameter(..., edge_axis="edge")`, then put
`table.routing_declaration()` under `spec["sparse_routing"]["K"]` before compiling.
Requests end in the edge axis instead of the two matrix axes. Its coordinates
must be `e0`, `e1`, ... in entry order. Nested time-varying parameters are sampled
with the leading axes, directly into the edge buffer. The default provider mode
continues to return dense matrices. Changing `edge_axis` is an explicit input
representation change; do not reuse a dense parameter buffer.

Run `uv run python examples/static_sparse_routing.py` for a manufactured
three-state control. Dense and edge routes match an independently assembled
linear generator and its eigendecomposition solution, using a fixed RK4
trajectory for comparison. Backend qualification separately checks NumPy/JAX/
Torch equations, conservation, forward/reverse derivatives and JAX tracing.
These controls do not establish adequacy for an applied model or solver.

## Inspect the ordered representation

![A source-by-target matrix labels the three nonzero entries e0, e1 and e2. The adjacent plot shows conserved population moving between a, b and c over time.](../assets/static-routing/figure.svg)

**Figure.** The matrix rows are sources and columns are targets. Edge-buffer
positions follow the declaration order, including its final c → a entry; they
are not discovered from runtime zeros. The right panel uses an independent
linear-system eigendecomposition for initial fractions (0.8, 0.1, 0.1).
Plotted coordinates and fractions are rounded to nine decimal places for portable
figure reproduction. The numerical checks use the unrounded arrays.
Every generator column is checked against both compiled representations, and
a refined Euler trajectory checks the final state. Markers distinguish states
without requiring color. Time and rate units are arbitrary for this control.

--8<-- "docs/assets/static-routing/summary.txt"

The initial flux is the source population times its edge coefficient. The
three values replace nine dense matrix entries for this declared ring. This
storage comparison is not a runtime claim: coordinate-mask lowering can be
slower than the dense path, as retained manufactured profiles have shown.
No measured throughput or application result is inferred from this figure.

Run `uv run python examples/illustrate_static_routing.py --check` to check the
committed source, plotted values and vector exports without Matplotlib. Render
with `uv run --with matplotlib==3.11.2 python examples/illustrate_static_routing.py`.
The [PDF](../assets/static-routing/figure.pdf) and
[plotted values](../assets/static-routing/data.json) are available for inspection.
