
## Public record contracts

Field order follows the public record. Frozen records are shallow: caller arrays and
nested mappings are not universally copied or made immutable. Treat compiler-owned
structures as read-only. Shapes refer to declared layouts, and units remain caller
responsibilities unless explicitly annotated. Diagnostics retain failures; none of
these records supplies general scientific validity or uncertainty certification.

### IRRecord

| Field | Meaning and contract |
| --- | --- |
| `type_name` | Portable type label; decoding does not import this Python class. |
| `fields` | Ordered (field name, readonly decoded value) pairs. |

### PortableIR

| Field | Meaning and contract |
| --- | --- |
| `manifest` | Canonical bounded typed-DAG JSON text; not executable closures or fitted arrays. |
| `identity` | Expected structural source identity against which canonical bytes are checked; a digest is not authentication. |
