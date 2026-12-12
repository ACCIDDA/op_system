
## Public record contracts

Field order follows the public record. Frozen records are shallow: caller arrays and
nested mappings are not universally copied or made immutable. Treat compiler-owned
structures as read-only. Shapes refer to declared layouts, and units remain caller
responsibilities unless explicitly annotated. Diagnostics retain failures; none of
these records supplies general scientific validity or uncertainty certification.

### CompiledRhs

| Field | Meaning and contract |
| --- | --- |
| `state_names` | Expanded scalar state order for flat arrays. |
| `param_names` | Required continuous-RHS scalar parameter names; observable/map-only requirements are separate. |
| `eval_fn` | Native flat (t, y, **params) callback; state and derivative shape (n_state,). |
| `meta` | Compiler metadata, including declared layouts and initial-state information; not a solver result or a general mutable configuration interface. |
| `operators` | Declared numerical operator descriptors; consumers own their discretization and execution. |
| `factorize_axes` | Declared axes that passed compiler independence checks; not statistical factorization. |
| `block_axes` | Per-axis state and parameter positions for the checked block layout. |
| `pytree_eval_fn` | Optional native callback on all naturally shaped state buffers; None on scalar fallback. |
| `template_shapes` | State-base to natural shape mapping when structured compilation succeeds; None on scalar fallback. Treat compiler-owned mappings as read-only. |
| `block_pytree_eval_fn` | Optional callback with the first factorized axis removed; None without a structured block path. |
| `block_template_shapes` | Per-block state shapes, or None when no block callback is available. |
| `history_requirements` | Structured history settings and model-local signal identifiers; empty without history operations. |
| `history_eval_fn` | Optional structured callback requiring a caller-owned HistoryProvider; no history storage or delay integration is supplied. |
| `body_eval_fn` | Optional callback returning signal-id to current-body native values before history queries. |
| `block_history_eval_fn` | Optional per-block counterpart of history_eval_fn. |
| `block_body_eval_fn` | Optional per-block counterpart of body_eval_fn. |
| `reactions` | In-scope named reaction records; these may omit dynamics listed in reaction_gaps. |
| `reaction_gaps` | Omitted dynamics and reasons; a reaction-only consumer must refuse or explicitly account for them. |
| `param_meta` | Detached read-only mapping of declared parameter metadata; not fitted parameter values. |
| `state_meta` | Detached read-only mapping of declared state annotations. |
| `axis_meta` | Detached read-only mapping of declared axis units and measures. |
| `observables` | Read-only mapping of named instantaneous observable evaluators; global observables may couple independent dynamic blocks. |
| `gauges` | Optional scaling analysis; None means not analyzed, distinct from analyzed rank zero. Finite probes do not prove identifiability. |
| `gauge_fix` | Optional explicit anchor/coordinate map, retaining the original group coordinates needed for inversion. |
| `impulses` | Immutable recorded state maps; the continuous RHS does not execute them. |

### CompiledReactant

| Field | Meaning and contract |
| --- | --- |
| `state_base` | Referenced state template base. |
| `state_axes` | Unpinned state axes aligned to reaction channels. |
| `full_axes` | Complete state-template axis order. |
| `pinned` | Fixed (axis, integer coordinate index) pairs. |
| `order` | Molecular reactant order; a catalyst may have no net stoichiometric change. |

### CompiledReaction

| Field | Meaning and contract |
| --- | --- |
| `name` | Declared transition name. |
| `from_base` | Source state base, or None for an external source-only flux. |
| `from_axes` | Unpinned source/channel axes in declared order. |
| `full_axes` | Complete source-template axis order, including pinned axes; source-only entries use the destination layout. |
| `to_base` | Destination state base. |
| `to_axes` | Destination axes copied from source indices. |
| `sum_axes` | Source axes reduced when depositing multiple source firings into one destination. |
| `pinned` | Fixed destination (axis, integer coordinate index) pairs. |
| `from_pinned` | Fixed source (axis, integer coordinate index) pairs; may differ from destination pins. |
| `propensity_fn` | Native (t, shaped_state, **params) rate callback. Output axes are from_axes followed by routed_axes. |
| `reactants` | Molecular reactant records, including catalysts. |
| `reactants_complete` | Whether reactants describes every state read by the propensity; false is not permission to assume a complete mass-action law. |
| `offsets` | (axis, integer step) destination shifts. Absorbing out-of-range events lose source mass; stay boundaries have zero propensity there. |
| `to_full_axes` | Complete destination-template axis order, or None for legacy shared full_axes layout. |
| `routed_axes` | Trailing propensity dimensions selecting routed/fan-out target coordinates. Same-slice routing diagonals are masked. |
| `dependencies` | Complete state-read selections when published for a non-product propensity; each order is one. |
| `propensity_order` | Optional whole-number bound on total logarithmic propensity elasticity; meaningful with the published dependencies. |
| `dependencies_complete` | Whether dependencies and propensity_order describe the complete state dependence; distinct from reactants_complete. |
| `resolved_propensity_fn` | Optional callback requiring callers to replace time tables by current-time slices; retains other layout requirements. |
| `time_varying_params` | Consumed table names and complete time-axis layouts. |
| `independent_axes` | Declared factorization axes checked for this reaction, independent of cancellations in summed drift. |
| `uses_time` | Whether the alias-expanded propensity explicitly references continuous time; table knots alone do not qualify frozen-rate execution. |

<span id="op_system.compile.Float64Array"></span>Float64Array is the static NumPy float64 ndarray annotation used by the flat callback typing. It performs no runtime cast; runtime namespace and precision follow the evaluator contract.

## Diagnostic vocabulary and legacy conversion typing

These existing immutable string bindings describe compiler diagnostics; use validation stages and exception types rather than parsing entire messages. The legacy ScalarLike conversion annotation is not permission to pass strings, bytes or None as solver state arrays. None of these bindings selects a backend or mutates a shared typing object.

<span id="op_system.compile.ScalarLike"></span>ScalarLike: Legacy scalar-conversion union annotation.

<span id="op_system.compile.INVALID_EXPRESSION_PREFIX"></span>INVALID_EXPRESSION_PREFIX: 'Invalid op_system expression.'

<span id="op_system.compile.COMPILATION_FAILED_PREFIX"></span>COMPILATION_FAILED_PREFIX: 'op_system compilation failed.'

<span id="op_system.compile.INVALID_STATE_SHAPE_PREFIX"></span>INVALID_STATE_SHAPE_PREFIX: 'state has an invalid shape/value.'

<span id="op_system.compile.INVALID_PARAMETERS_PREFIX"></span>INVALID_PARAMETERS_PREFIX: 'Invalid parameters for op_system.'

<span id="op_system.compile.UNSUPPORTED_FEATURE_PREFIX"></span>UNSUPPORTED_FEATURE_PREFIX: 'Unsupported op_system feature.'

<span id="op_system.compile.DISALLOWED_ATTRIBUTE_ACCESS"></span>DISALLOWED_ATTRIBUTE_ACCESS: 'disallowed attribute access'

<span id="op_system.compile.ONLY_ATTRIBUTE_CALLS_ALLOWED"></span>ONLY_ATTRIBUTE_CALLS_ALLOWED: 'only attribute calls allowed'

<span id="op_system.compile.DISALLOWED_FUNCTION_CALL"></span>DISALLOWED_FUNCTION_CALL: 'disallowed function call'

```python
from op_system import compile as compiler

messages = (
    compiler.INVALID_EXPRESSION_PREFIX,
    compiler.COMPILATION_FAILED_PREFIX,
    compiler.INVALID_STATE_SHAPE_PREFIX,
    compiler.INVALID_PARAMETERS_PREFIX,
    compiler.UNSUPPORTED_FEATURE_PREFIX,
    compiler.DISALLOWED_ATTRIBUTE_ACCESS,
    compiler.ONLY_ATTRIBUTE_CALLS_ALLOWED,
    compiler.DISALLOWED_FUNCTION_CALL,
)
assert all(isinstance(message, str) and message for message in messages)
```
