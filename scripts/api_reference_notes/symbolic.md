
## Public record contracts

Field order follows the public record. Frozen records are shallow: caller arrays and
nested mappings are not universally copied or made immutable. Treat compiler-owned
structures as read-only. Shapes refer to declared layouts, and units remain caller
responsibilities unless explicitly annotated. Diagnostics retain failures; none of
these records supplies general scientific validity or uncertainty certification.

### DerivativeValues

| Field | Meaning and contract |
| --- | --- |
| `state` | Native dense df/dy matrix, shape (states, states). |
| `parameters` | Native dense df/dtheta matrix, shape (states, parameters). |
| `observable_state` | Native dense dg/dy matrix, shape (observables, states). |
| `observable_parameters` | Native dense dg/dtheta matrix, shape (observables, parameters). |

### SymbolicDerivatives

| Field | Meaning and contract |
| --- | --- |
| `model` | Structural source identity. |
| `state_names` | Ordered derivative-state coordinates. |
| `parameter_names` | Ordered scalar derivative parameters, including observable-only parameters. |
| `observable_names` | Ordered measured-output names. |
| `expressions` | Flattened symbolic expressions for the four dense derivative blocks; evaluation exposes the shaped matrices. |
| `state_dependencies` | Conservative boolean state dependency matrix, independent of current values. |
| `block_axes` | Existing compiler-checked independent axes; not statistical independence. |

### JuliaExport

| Field | Meaning and contract |
| --- | --- |
| `model` | Structural identity of the source model, not emitted code. |
| `state_names` | Ordered expanded states. |
| `parameter_names` | Ordered scalar parameters expected by emitted code. |
| `observable_names` | Ordered observable outputs. |
| `code` | Generated bounded Julia source text; emitting text does not execute or validate an external tool. |
| `rational` | Whether all emitted expressions lie in the supported rational subset. |
| `emitter_schema_version` | Version of the emitter contract. |
