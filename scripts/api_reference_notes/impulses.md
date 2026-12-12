## Recorded state-map record fields

These immutable tuple records describe a fixed event schedule and its compiled
maps. All updates read the same pre-event state. Evaluators leave their input
state unchanged and return the complete post-event state; callers must not assume
that every returned buffer is a new allocation. No integration, uncertainty
estimate, event detection or derivative with respect to event time is supplied.

### ImpulseUpdate

| Field | Meaning and contract |
| --- | --- |
| `target` | Existing state selector with every template axis specified; coordinates may be pinned. Update selections within one event must be disjoint. |
| `operation` | `add`, `multiply` or `set`, applied to the selected pre-event values. |
| `expression` | Restricted pointwise arithmetic expression, evaluated against the common pre-event state. |

### CompiledImpulse

| Field | Meaning and contract |
| --- | --- |
| `time` | Finite recorded time, fixed before solving or differentiation. Compiled schedules are strictly increasing. Time units are caller-owned. |
| `updates` | Immutable tuple of disjoint ImpulseUpdate definitions. Conservation is not inferred or certified. |
| `parameter_axes` | Required `(parameter name, axis-name tuple)` pairs for the map, separate from continuous RHS requirements. |
| `parameter_shapes` | Required `(parameter name, complete input shape)` pairs, in the declared model layout. Scalars have shape `()`. |
| `eval_fn` | `(t, y, **params)` on the complete flat pre-event state, returning the same-shaped post-event state in its native namespace. Calling the map does not schedule it. |
| `pytree_eval_fn` | Equivalent map on complete named state buffers with their natural shapes. |

The [executed recorded-map guide](../guides/impulses.md) checks a pinned update
against explicit post-event values. It also states the shape/normalization
refusals, right-continuous observation convention, provider handshake and
unsupported coordinate/gauge composition. The consuming solver owns step
splitting, endpoint policy and invalidation of cached integration history.
