
## Public record contracts

Field order follows the public record. Frozen records are shallow: caller arrays and
nested mappings are not universally copied or made immutable. Treat compiler-owned
structures as read-only. Shapes refer to declared layouts, and units remain caller
responsibilities unless explicitly annotated. Diagnostics retain failures; none of
these records supplies general scientific validity or uncertainty certification.

### BlockStructure

| Field | Meaning and contract |
| --- | --- |
| `name` | Checked block-axis name. |
| `size` | Number of coordinates on that axis. |
| `state_axis_positions` | (state base, axis position) entries in natural state buffers. |
| `parameter_axis_positions` | (parameter base, axis position or None) entries; scalar parameters broadcast. |

### DependencyRows

| Field | Meaning and contract |
| --- | --- |
| `output_names` | Ordered output groups: expanded scalar derivatives or complete named observables. |
| `output_shapes` | One shape per output group; scalar shape is (). |
| `input_names` | Ordered input columns; parameter columns identify complete runtime buffers. |
| `rows` | Conservative input-column indices for each output; an edge may have zero derivative at a particular point. |
| `time_dependent` | Per-output explicit time-read flags; not a trajectory-constancy statement. |

### DependencyStructure

| Field | Meaning and contract |
| --- | --- |
| `model` | Structural source identity, excluding fitted values. |
| `status` | reported or unsupported; unsupported is not an empty dependency pattern. |
| `reasons` | Coverage/refusal explanations. |
| `state` | RHS-to-state DependencyRows, or None when unsupported. |
| `parameters` | RHS-to-parameter DependencyRows, or None when unsupported. |
| `observable_state` | Observable-to-state DependencyRows, or None when unsupported. |
| `observable_parameters` | Observable-to-parameter DependencyRows, or None when unsupported. |
| `parameter_axes` | Named runtime parameter-buffer axes. |
| `block_axes` | Snapshots of existing checked block proofs; no second separability analysis. |
| `limits` | (maximum states, maximum edges, maximum IR nodes) construction bounds. |
