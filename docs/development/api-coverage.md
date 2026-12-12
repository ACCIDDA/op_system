# Public API and executable coverage

The [API inventory](../api-reference/inventory.md) maps each supported import to
its reference, owned methods, record fields and existing authoring workflows.
Its checked source is `scripts/api_inventory.json`. Explicit module exports and,
where no export list exists, directly defined public classes/functions are in
scope, including locally declared constants and typing aliases where no export
list exists. Imported implementation dependencies are not supported exports.

New public modules or exports require an explicit inventory entry. A field or
owned method change also fails the inventory guard. Record descriptions come
from rendered Attributes sections or checked reference tables. The strict docs
gate checks actual built anchors and table content and rejects private member
anchors. It does not infer documentation quality merely from a symbol occurring
in source text. Keep the semantic example mapping under review when changing API
behavior: passing this structural guard alone cannot establish numerical validity.

| User task | Actual source executed | Known answer or retained boundary |
| --- | --- | --- |
| Declare and compile named compartments | [Getting started](../guides/getting-started.md), README, independent reaction example | Independent SEIR cell flows and conservation; reserved constraints do not mask states. |
| Inspect parameters and physical measures | [Parameters](../guides/parameter-declarations.md), [state representations](../guides/state-representations.md), [observables](../guides/latent-observables.md) | Declared shapes, weighted totals, separate RHS/observable requirements; annotations do not verify dimensions. |
| Resolve forcing, renewal and aging | [Time tables](../guides/time-indexed-parameters.md), [renewal](../guides/renewal-births.md), [aging](../guides/aging-chains.md) | Guide assertions and existing independent controls; no blanket solver-accuracy claim. |
| Export dependencies, equations, diagrams and IR | [Dependencies](../guides/dependency-structure.md), [LaTeX](../guides/latex-export.md), [diagrams](../guides/transition-diagrams.md), [portable IR](../guides/portable-ir.md) | Explicit identities, natural/declared view, dense derivative matrices and bounded export refusals. |
| Check reported numerical agreement | [Qualification](../guides/numerical-qualification.md) | Independent reference equations and conditional residual checks; host diagnostics retain failures. |
| Use recorded maps and positive coordinates | [Maps](../guides/impulses.md), [coordinates](../guides/log-state-coordinates.md), scaling/log source examples | Unchanged input, selected post-map values, domain flags and round trips; event-time/gauge composition limits remain explicit. |
| Map independent blocks or apply native actions | [Batching](../guides/batched-models.md), [actions](../guides/native-actions.md) | Required native backend jobs execute actual guide source; dynamic independence does not imply statistical factorization. |
| Use optional native CPU lowering | [Numba](../guides/numba.md) | Required optional compiler job executes packing/evaluation; no silent fallback or performance claim. |
| Bind a framework lifecycle and sparse support | [Provider reference](../api-reference/provider.md), [campaign](../guides/provider-campaign.md) | Checked provider source companion and published-floor/development installed-wheel controls. |

`examples/public_api.py` supplements these workflows with direct inspection,
serialization, dense actions and diagnostic failures. It prints transfer RHS
`[-1, 1]`, decay JVP `[-1.5]` and retention of an invalid coordinate-domain flag.
It also executes the source examples behind the existing scaling/log-coordinate
tables, including the adverse nonconserved log-Euler total. It runs no scientific
input, full inference or benchmark campaign.

Protocol methods and shared aliases describe concrete callbacks and array
implementations; the tests do not call abstract protocol stubs or mutate typing
objects. Deprecated compile-time backend selectors remain ignored; namespace
selection follows native input arrays. Normalized IR fields are compiler-owned
diagnostics, not a promise of a stable external AST constructor. Use the versioned
portable envelope for interchange. CLI file reading requires its documented YAML
dependency. Julia emission is distinct from running an external Julia tool.

The provider has a separate GPL distribution and version. Only directly owned
fields and lifecycle overrides are in its inventory; inherited Pydantic/framework
utilities retain their upstream contracts. Its literal source companion runs
against both the pinned development framework and the installed published floor.

Core-only CI executes all complete core guide blocks. Required JAX/Numba jobs
execute their optional guide blocks without selected skips. A separate Python
3.12 job installs the coordinate guide's declared `op-engine==0.8.0` consumer and
executes both guide blocks. GPU, external Julia execution and scientific campaigns
remain distinct qualifications; links to them are not represented as core CI
execution. Versioned releases remain immutable; this dev inventory may describe
changes not present in the latest released distribution.
