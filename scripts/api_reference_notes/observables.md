## Observable record fields

These immutable tuple records describe instantaneous quantities. They do not
contain fitted values, uncertainty estimates, observation noise or trajectory
history. Definitions and coordinate/measure tuples are detached metadata.
Evaluator closures retain the compiled layout; their returned native arrays may
be views. Treat input and output arrays as immutable rather than assuming a copy.

### ObservableReduction

| Field | Meaning and contract |
| --- | --- |
| `kind` | `sum` uses unit weights; `integral` uses explicitly declared physical measures, once per reduced axis. No inferred geometry or legacy equation quadrature. |
| `axes` | Nonempty tuple of distinct declared axes removed by reduction, disjoint from the output axes. |

### ObservableDefinition

| Field | Meaning and contract |
| --- | --- |
| `name` | Output identifier, unique within the compiled model. |
| `expression` | Restricted pointwise expression in state, parameters and time. A declared coordinate selects a node; it does not interpolate. |
| `axes` | Output axes after reduction, in output order; empty for a scalar. |
| `reduction` | ObservableReduction, or None for no reduction. |
| `units` | Optional declared output-unit string; no dimensional verification or conversion. |
| `description` | Optional human-readable annotation, not a scientific validity assertion. |

### CompiledObservable

| Field | Meaning and contract |
| --- | --- |
| `definition` | Validated backend-neutral ObservableDefinition. |
| `output_shape` | Native output shape in definition.axes order; `()` for a scalar. |
| `coordinates` | `(axis, coordinate-label tuple)` entries in output-axis order. |
| `state_dependencies` | Sorted referenced state-base names. These are direct expression dependencies, not all solution sensitivities. |
| `parameter_shapes` | Required `(parameter name, complete input shape)` pairs; scalar shape is `()`. Observable-only requirements remain separate from continuous RHS parameters. |
| `time_dependent` | True for an explicit time reference. False does not mean that a state-dependent observable is constant along a trajectory. |
| `measure_requirements` | `(axis, AxisMeasure)` pairs for declared physical measures applied by this evaluator. Static measures are not estimated by compilation. |
| `eval_fn` | `(t, y, **params)` on a complete flat state of shape `(len(state_names),)`, returning output_shape in the state namespace/dtype. |
| `pytree_eval_fn` | Equivalent evaluator on all state bases at their natural shapes, including zero-dimensional scalar arrays. |

The [executed observable guide](../guides/latent-observables.md) distinguishes
RHS parameters from observable-only parameters and gives the evaluator's array
and failure contracts. Invalid definitions fail during normalization/compilation;
runtime shape and namespace checks still apply. Compilation establishes neither
physical dimensional consistency nor numerical accuracy along a solved path.
