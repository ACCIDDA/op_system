
## Additional public records

Packed compiler inputs are explicitly copied as described in the Numba guide.
Normalization metadata and lazy sequences are compiler-owned diagnostic structures;
treat them as read-only. They contain no solver result or uncertainty estimate.

### BufferLayout

| Field | Meaning and contract |
| --- | --- |
| `name` | State or parameter buffer base name. |
| `shape` | Complete unpacked shape; () for a scalar. |
| `offset` | Starting offset in the packed flat array; size is the product of shape. |

### CompilationSeconds

| Field | Meaning and contract |
| --- | --- |
| `generation` | Measured source-generation wall seconds. |
| `optional_import` | Measured optional-compiler import wall seconds. |
| `native_compilation` | Measured eager native compilation wall seconds; not warm execution time. |

### NumbaRhs

| Field | Meaning and contract |
| --- | --- |
| `model` | Structural source identity. |
| `dtype` | The single float32 or float64 precision for this artifact. |
| `state_names` | Expanded state order for native flat evaluation. |
| `state_layout` | Ordered BufferLayout entries for packing complete natural state buffers. |
| `parameter_layout` | Ordered BufferLayout entries for complete runtime parameter buffers. |
| `source` | Generated bounded source text, not a general Python compiler interface. |
| `compilation_seconds` | Separate generation, optional-import and native-compilation costs. |
| `kernel` | The eagerly compiled native signature. Direct callers own dtype/layout validation; evaluate adds Python-side checks. |

The executed optional Numba guide covers packing, evaluation and their refusal/ownership contracts; the qualification job requires the compiler and rejects skipped selected cases.
