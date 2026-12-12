
## Public record contracts

Field order follows the public record. Frozen records are shallow: caller arrays and
nested mappings are not universally copied or made immutable. Treat compiler-owned
structures as read-only. Shapes refer to declared layouts, and units remain caller
responsibilities unless explicitly annotated. Diagnostics retain failures; none of
these records supplies general scientific validity or uncertainty certification.

### ExpressionString

| Field | Meaning and contract |
| --- | --- |
| `source` | Validated source expression string. |
| `ast` | Cached Python AST; compiler-owned parsed structure, not a mutation interface. |
| `names` | Immutable set of referenced symbol names. |

### ExprRhs

| Field | Meaning and contract |
| --- | --- |
| `state_names` | Expanded flat state order. |
| `equations` | Per-cell expression sequence; may be lazy, not necessarily a tuple. |
| `aliases` | Named source expressions; compiler-owned mapping. |
| `param_names` | Ordered required parameter names. |
| `all_symbols` | Immutable set of discovered symbols. |
| `meta` | Normalized metadata; contains compiler-owned nested structures, not a deep-immutable user configuration. |
| `state_templates` | Declared state templates before scalar expansion. |
| `shaped_params` | Runtime parameter bases and named axes. |
| `time_varying_params` | Runtime table bases and complete axis layouts. |
| `aliases_ir` | Alias-inlined scalar-path IR mapping; compiler diagnostic structure. |
| `equations_ir` | Scalar-path IR sequence; None entries denote unavailable lowering. |
| `aliases_ir_reduce` | Alias IR retaining reductions for vector lowering. |
| `equations_ir_reduce` | Equation IR retaining reductions for vector lowering. |
| `alias_templates` | Declared shaped alias templates. |

### TransitionsRhs

| Field | Meaning and contract |
| --- | --- |
| `state_names` | Expanded flat state order. |
| `equations` | Per-cell expression sequence; may be lazy, not necessarily a tuple. |
| `aliases` | Named source expressions; compiler-owned mapping. |
| `param_names` | Ordered required parameter names. |
| `all_symbols` | Immutable set of discovered symbols. |
| `meta` | Normalized metadata; contains compiler-owned nested structures, not a deep-immutable user configuration. |
| `state_templates` | Declared state templates before scalar expansion. |
| `shaped_params` | Runtime parameter bases and named axes. |
| `time_varying_params` | Runtime table bases and complete axis layouts. |
| `aliases_ir` | Alias-inlined scalar-path IR mapping; compiler diagnostic structure. |
| `equations_ir` | Scalar-path IR sequence; None entries denote unavailable lowering. |
| `aliases_ir_reduce` | Alias IR retaining reductions for vector lowering. |
| `equations_ir_reduce` | Equation IR retaining reductions for vector lowering. |
| `alias_templates` | Declared shaped alias templates. |
| `reactions_ir` | In-scope named transition propensity IR and axis bookkeeping, independent of summed drift. |
| `reaction_gaps_ir` | Omitted transition artifacts and reasons; compilation may add further gaps. |

## Additional public records

Packed compiler inputs are explicitly copied as described in the Numba guide.
Normalization metadata and lazy sequences are compiler-owned diagnostic structures;
treat them as read-only. They contain no solver result or uncertainty estimate.

### PinnedToken

| Field | Meaning and contract |
| --- | --- |
| `axis` | Declared selector axis name. |
| `coord` | Fixed coordinate label in that axis. |

### WildcardToken

| Field | Meaning and contract |
| --- | --- |
| `axis` | Declared selector axis expanded over its coordinates. |

### StateTemplate

| Field | Meaning and contract |
| --- | --- |
| `base` | State or alias template base name. |
| `axes` | Named axes in natural buffer order. |
| `shape` | Number of coordinates per axis. |
| `expanded_names` | Per-cell scalar names in flat layout order; may be lazy. |
| `coord_assignments` | Per-cell coordinate assignments aligned to expanded_names; may be lazy. |
| `offset` | First scalar cell position in the full flat layout. |

<span id="op_system.specs.SelectorToken"></span>SelectorToken is the shared union of WildcardToken and PinnedToken, not a runtime constructor. Use normalization to obtain selectors in supported layouts.

ExprRhs.observables_ir and TransitionsRhs.observables_ir return tuples of compact compiler-owned observable IR diagnostics. Private IR entry classes are not external construction interfaces; use CompiledRhs.observables for numerical evaluation and PortableIR for versioned interchange.
