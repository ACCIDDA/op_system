
## Public record contracts

Field order follows the public record. Frozen records are shallow: caller arrays and
nested mappings are not universally copied or made immutable. Treat compiler-owned
structures as read-only. Shapes refer to declared layouts, and units remain caller
responsibilities unless explicitly annotated. Diagnostics retain failures; none of
these records supplies general scientific validity or uncertainty certification.

### DiagramTransition

| Field | Meaning and contract |
| --- | --- |
| `source` | Expanded source state, or None for external input. |
| `target` | Expanded target state, or None for a displayed loss. |
| `rate` | Symbolic declared rate expression, not a fitted or integrated value. |
| `name` | Optional declared transition name. |
| `rate_kind` | per_capita_hazard for ordinary transfers, absolute_flux for source-only input. |

### TransitionDiagram

| Field | Meaning and contract |
| --- | --- |
| `states` | Expanded state labels in graph order. |
| `transitions` | Declared flow edges; these are not state-dependency edges. |
| `structure_digest` | Digest of graph records only, not complete model identity or numerical evidence. |
| `dot` | Escaped Graphviz DOT text; rendering requires Graphviz separately. |
