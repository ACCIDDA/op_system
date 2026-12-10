# `op_system`

`op_system` validates YAML/JSON-friendly specifications for spatial and
trait-structured PDEs, nonlocal integral/mixing dynamics, compartmental flows,
ODEs and stochastic reaction networks. It compiles shaped-state evaluators
and publishes operator, reaction and observable contracts. Numerical consumers
supply discretization and time/event integration. The core can be used directly
or through a separate [`flepimop2`](https://github.com/ACCIDDA/flepimop2) provider.

Read the [worked vignettes](guides/worked-vignettes.md) for on-site models, figures,
interpreted results and reproduction commands.

## Choose a route

| Goal | Start here |
| --- | --- |
| Build a first model | [Specification guide](guides/getting-started.md) and [capabilities](guides/capabilities.md) |
| Inspect equations, coordinates and diagrams | [Representation workflow](guides/model-representations.md) |
| Bind and run a framework campaign | [Provider walkthrough](guides/provider-campaign.md) |
| Establish a numerical/backend contract | [Numerical qualification](guides/numerical-qualification.md) and [backend checks](guides/backend-qualification.md) |

Use the version selector to match installed code: `latest` selects the published
release, a numeric version is immutable, and `dev` follows public `main`.
New guides on `dev` can describe source interfaces added after the last release.
The navigation separates model specification, inspection/export, numerical
qualification, framework integration, contributor material and API reference.

The test suite covers NumPy, concrete and traced JAX arrays, and raw PyTorch
tensors. Other Array API implementations may work through
`array-api-compat`, but should be qualified before production use.

## Installation

```bash
pip install op-system
```

## Main interfaces

- `compile_spec(...)` validates, normalizes, and compiles a loaded mapping.
- `normalize_rhs(...)` normalizes without compilation.
- `validate_spec(...)` returns a structural validation report.
- `compile_rhs(...)` creates a reusable `CompiledRhs` object.
- `CompiledRhs.eval_fn(...)` evaluates a flat state vector.
- `CompiledRhs.pytree_eval_fn(...)` evaluates shaped state mappings.
- `CompiledRhs.block_pytree_eval_fn(...)` supports hierarchical block-axis
  vectorization using the specification's `factorize_axes` declaration.

Start with the [model specification guide](guides/getting-started.md) and its
executable age-structured SEIR example. See the [repository README](https://github.com/ACCIDDA/op_system#readme) for a
worked example and the navigation for the specification and API references.

## Array namespace boundary

The array namespace is selected from input arrays at call time. A numerical
engine selects integration methods, while a provider adapts framework interfaces.
See [array namespace terminology](guides/array-namespaces.md). Keep model
expressions within the documented allowlist, and validate an additional backend
against the package's conformance tests before treating it as supported in a
production workflow.

## Contributing and citation

The [contributor guide](development/contributing.md) covers setup, focused PRs,
required checks, and support. [Citation and archiving](development/citation-and-archiving.md)
explains attribution, release identifiers, and the software-paper archive plan.

See [capabilities and executable examples](guides/capabilities.md) for current interfaces,
optional dependencies, limitations and the checks that run in CI.
