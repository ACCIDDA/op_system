## Provider ownership and lifecycle

<span id="flepimop2.system.op_system.__version__"></span>
The public provider __version__ is an installed distribution version string;
it is read as metadata, not called or used to infer core publication.

The framework constructs OpSystemSystem from its inline spec. Its own
model_post_init compiles once and prepares native callbacks/options. Calling that
hook manually is not an alternative construction interface. requested_parameters
reports complete named layouts, including initial-state seeds and map-only inputs;
model_state returns an empty framework state specification. Engines own initial
state assembly using options and resolved parameters. Inherited framework and
Pydantic methods retain their upstream contracts; they are not new compiler APIs.

SparseTableEntry contains index (one label per table axis) and value (a number or
parameter configuration). SparseTableParameter owns indices (trailing request
axes), entries (ordered unique support) and optional edge_axis. support returns
the resolved index tuples; sample resolves entries and constructs the requested
dense or explicit-edge buffer. routing_declaration returns the matching static
core support and refuses use without edge_axis. Shapes and order must match the
core declaration exactly; compact storage does not imply faster evaluation.

The version string identifies the installed provider distribution independently
of the core. Configuration records and their nested lists/mappings are not
deep-immutable. Treat compiled options as read-only; array ownership and native
namespace limits are described by the callback and parameter interfaces.

### OpSystemSystem

| Owned attribute | Contract |
| --- | --- |
| `state_change` | Framework FLOW declaration for continuous state derivatives. |
| `spec` | Required already-loaded inline specification mapping. Construction compiles it; mutating the mapping afterward is not a recompilation API. |
| `model_config` | Pydantic class configuration allowing extra framework fields, not a model-state buffer or a new statistical parameter. |

### SparseTableEntry

| Field | Meaning and contract |
| --- | --- |
| `index` | Coordinate-label tuple, one entry per table axis. |
| `value` | Numeric entry or nested parameter configuration resolved over leading request axes. |

### SparseTableParameter

| Owned attribute | Contract |
| --- | --- |
| `indices` | Ordered trailing table axes; an axis may repeat. |
| `entries` | Ordered list of unique SparseTableEntry support records; configuration is not deep-immutable. |
| `edge_axis` | Optional parameter-only edge axis, ordered exactly like entries. None retains dense-table mode. |

The [provider campaign](../guides/provider-campaign.md) distinguishes the published
framework floor from the pinned development framework. The checked source
companion below exercises construction, requests, model-state metadata, sparse
support and sampling without running a campaign or changing a consumer runtime.

```{.python}
--8<-- "flepimop2-op_system/examples/public_api.py"
```
