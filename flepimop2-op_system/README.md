# flepimop2-op_system

[![Core/provider CI](https://github.com/ACCIDDA/op_system/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/ACCIDDA/op_system/actions/workflows/ci.yaml)
[![Provider PyPI](https://img.shields.io/pypi/v/flepimop2-op-system)](https://pypi.org/project/flepimop2-op-system/)
[![Docs](https://img.shields.io/badge/docs-provider-blue)](https://accidda.github.io/op_system/dev/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](https://github.com/ACCIDDA/op_system/blob/main/flepimop2-op_system/LICENSE)

Provider `0.14.0` requires `op-system==0.14.0`. Check PyPI for the versions
currently published. Use
[release documentation](https://accidda.github.io/op_system/latest/) for the
published pair; development links below can describe newer source interfaces.


`flepimop2-op_system` provides the `flepimop2` system adapter for `op_system`.
Provider-specific release notes are maintained in the
[provider changelog](https://github.com/ACCIDDA/op_system/blob/main/flepimop2-op_system/CHANGELOG.md). Core `op-system` releases have an
independent lifecycle and do not publish this provider.

It packages the `flepimop2.system.op_system` provider so `flepimop2` can load
compiled models with spatial or trait-structured fields, nonlocal interactions,
compartmental dynamics and reaction channels. The provider carries coordinate
and operator metadata to an engine; that numerical consumer owns discretization,
operator staging and time/event integration.

For a complete published-floor NumPy run, see the
[provider campaign walkthrough](https://accidda.github.io/op_system/dev/guides/provider-campaign/).
It covers YAML, module resolution, parameter requests, binding, execution and
independent output checks. Core-only users need neither provider nor framework.

## Read a compiler result

The [illustrated core example](https://accidda.github.io/op_system/latest/guides/capabilities/#read-the-compiled-output)
shows held forcing, independent replicate shapes and a generated drift/population
table. It evaluates a fixed state; an engine owns time integration.

| Concern | System provider supplies | Numerical consumer owns |
| --- | --- | --- |
| State layout | State names, template shapes and axis metadata | Initial-state assembly and solver layout |
| Dynamics | Bound RHS and supported reaction/operator metadata | Integration method and numerical accuracy |
| Time tables | Interpolation policy and forcing breakpoints | Step/event boundaries and correctly resolved values |

Bound system steppers accept and return Flepimop2's namespace-neutral `Array`
protocol. The provider performs no state conversion: NumPy, JAX, and other
supported array namespaces are selected by the state supplied by the numerical
engine. `module: op_system` selects this system provider; it does not select an
array namespace. There is no `array_backend` configuration field. See the
[terminology guide](https://accidda.github.io/op_system/dev/guides/array-namespaces/) for legacy compiler
keyword compatibility.

The wheel ships `py.typed` for downstream type checking. Repository quality
checks run strict mypy on the adapter in its separate environment; the root
compiler's mypy exclusion does not bypass that check. `just build-all` and CI's
`provider-typing` job additionally check the installed wheel's public types and
verify that an invalid state argument fails strict downstream typing.

System options preserve normalized axis metadata for engine providers:
`axis_order`, `axis_sizes`, numeric `axis_coords`, original `axis_labels`, and
declared `axis_types`. Consumers can therefore distinguish categorical,
ordinal, and continuous semantics without inferring them from coordinate values.

An axis that the flepimop2 configuration declares does not have to be declared again. Give
only its name in the spec:

```yaml
axes:
  age: {kind: categorical, labels: [young, old]}

systems:
  decay:
    module: op_system
    state_change: flow
    spec:
      kind: expr
      axes: [age]
      state: ["S[age]"]
      equations: {"S[age]": "-b[age] * S[age]"}
```

This gives the same model as a declaration in the spec with these labels, or with the
points of a continuous axis as `coords`. `integrate_over` then uses trapezoidal weights
from the first to the last point. These are midpoints of bins, so the integral leaves out
half a bin at each end. Declare an axis in the spec to choose its coordinates, to make it
`ordinal`, or to add units or a measure. Names and declarations can be mixed.

Such a system compiles when it receives the axes: in `set_axes(axes)`, or in
`model_state(axes)` or `requested_parameters(axes)` if that comes first. Until then it has
no options and cannot be bound, and an error in its spec is only reported in this call. It
cannot be used again with other axes. op_engine reads the options when flepimop2 validates
the system. It therefore needs a flepimop2 version that calls `set_axes` before this
([flepimop2#391](https://github.com/ACCIDDA/flepimop2/issues/391)). With an older version,
declare the axes in the spec.

If a parameter has an axis that is declared both in the inline spec and under `axes` of
the flepimop2 configuration, the two declarations must agree. The provider refuses another
size, and other labels of a categorical axis. It warns about other coordinates of a
continuous axis, and a later release will refuse them. flepimop2 evaluates functions at the
midpoints of bins: for the coordinates 0, 30, 60, use `domain: [-15, 75]` and `size: 3`.
For unequal distances, declare labels in the configuration and give the parameters as
arrays. Labels in the configuration for a continuous axis of the spec are compared by size
only, and so are labels in the spec that are not numbers with coordinates.

Time-indexed parameter tables select interpolation through the inline spec's
`time_interpolation` field: `linear` is the default, and `previous` holds the
value at each coordinate until the next, including the new value at an exact
boundary. Both policies clamp beyond the endpoints. All bound flat, PyTree,
block, and reaction steppers share the policy and preserve the state's array
namespace.

The provider also exposes `time_axis`, `time_interpolation`, `time_coordinates`,
and `forcing_breakpoints` through `system.option(...)`. Coordinates and
breakpoints are immutable tuples. Hold-mode tables publish all coordinates
after the first as possible forcing changes; linear tables and unused time axes
publish no breakpoints. A single-coordinate time table is constant and has no
forcing changes. Parameter requests still include the complete declared time
axis, so the parameter producer supplies the full table at run time.

An engine can use these options to configure forcing boundaries independently
of its output grid. Exact breakpoint SSA also requires every other external
time dependency in the propensity to be constant between those boundaries.
The provider exposes the schedule; the engine chooses how to consume it.

It also provides the `sparse_table` parameter module, which assembles a dense
array for a routing transition's matrix parameter (for example
`eta[time, imm:i, imm:j]`) from a declared support. Each entry is a number or
any nested parameter configuration, sampled with the request's leading axes:

```yaml
parameter:
  eta:
    module: sparse_table
    indices: [imm, imm]
    entries:
      - index: [x0, x3]
        value: {module: fixed, value: 0.2}
      - index: [x5, x7]
        value: 1.0
```

Off-support entries are zero. `SparseTableParameter.support(axes)` returns
the support positions for inference.

From 0.13.0, the provider also supports an explicit edge-buffer representation with
`SparseTableParameter(..., edge_axis="edge")` and a matching `sparse_routing`
compiler declaration. This changes the input shape; the default mode above
still returns a dense matrix. See
[static routing support](https://accidda.github.io/op_system/dev/guides/static-sparse-routing/)
for exact support/order restrictions and the manufactured checks. Smaller
parameter storage does not establish a runtime speedup.

For an `erfc` mixing kernel on numeric coordinates, declare `axes: [age, age]`
and `params: {scale: 1.0, sigma: 2.0}`. The provider constructs the float64 host
matrix `C[i, j] = scale * erfc(abs(age[i] - age[j]) / sigma)` once when the
system is built. It uses Python's [complementary error function](https://docs.python.org/3/library/math.html#math.erfc)
directly to preserve small positive tail values; SciPy is not a runtime
dependency. Kernel declarations without axes retain their existing scalar
`params.value` behavior.

The provider source headers grant GPL version 3 **or any later version**
(`GPL-3.0-or-later`). The standalone core uses MIT. Cite each distribution's
exact released version and preserve the relevant license when reusing code.
