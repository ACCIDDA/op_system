
## Public record contracts

Field order follows the public record. Frozen records are shallow: caller arrays and
nested mappings are not universally copied or made immutable. Treat compiler-owned
structures as read-only. Shapes refer to declared layouts, and units remain caller
responsibilities unless explicitly annotated. Diagnostics retain failures; none of
these records supplies general scientific validity or uncertainty certification.

### QualificationFixture

| Field | Meaning and contract |
| --- | --- |
| `name` | Human-readable fixture identifier. |
| `state` | Caller-supplied complete shaped state buffers; the tuple does not deep-copy or freeze arrays. |
| `params` | Caller-supplied parameter values. |
| `time` | Evaluation time in caller units; default zero. |
| `direction` | Optional shaped state tangent for derivative comparisons. |

### InvariantCheck

| Field | Meaning and contract |
| --- | --- |
| `name` | Residual check identifier. |
| `callback` | Independent (time, state, derivative, params) residual-to-zero callback. |
| `condition` | Caller-declared applicability condition; the tool does not prove it holds. |
| `atol` | Absolute residual tolerance, in the residual units. |

### QualificationConfig

| Field | Meaning and contract |
| --- | --- |
| `rtol` | Finite nonnegative relative reference tolerance. |
| `atol` | Finite nonnegative absolute reference tolerance, in output units. |
| `derivative_step` | Finite positive directional finite-difference step. |
| `derivative_rtol` | Finite nonnegative relative derivative tolerance. |
| `derivative_atol` | Finite nonnegative absolute derivative tolerance. |

### QualificationReport

| Field | Meaning and contract |
| --- | --- |
| `fixtures` | Host diagnostic records for every attempted fixture/evaluator combination, including failures. |

### NumericalCheck

| Field | Meaning and contract |
| --- | --- |
| `name` | Check identifier. |
| `passed` | Whether this numerical check passed its declared controls. |
| `max_abs_error` | Maximum absolute discrepancy, or None when unavailable/nonfinite. |
| `errors` | Retained failure explanations. |
| `condition` | Optional applicability condition. |
| `rtol` | Relative comparison tolerance. |
| `atol` | Absolute comparison tolerance. |
| `step` | Optional derivative finite-difference step. |

### ArrayComparison

| Field | Meaning and contract |
| --- | --- |
| `state` | Compared state-base name. |
| `shape` | Produced derivative shape. |
| `reference_shape` | Independent reference shape. |
| `input_dtype` | Input array dtype text. |
| `output_dtype` | Produced derivative dtype text. |
| `reference_dtype` | Reference dtype text. |
| `finite` | Whether compared arrays were finite. |
| `passed` | Combined value/layout/precision check result. |
| `max_abs_error` | Maximum absolute discrepancy, or None when undefined. |
| `max_relative_error` | Maximum relative discrepancy, or None when undefined. |
| `errors` | Retained diagnostic explanations. |

### FixtureQualification

| Field | Meaning and contract |
| --- | --- |
| `fixture` | Attempted fixture name. |
| `evaluator` | Requested flat, structured or block layout. |
| `backend` | Detected array namespace. |
| `time` | Fixture evaluation time. |
| `rtol` | Reference relative tolerance. |
| `atol` | Reference absolute tolerance. |
| `arrays` | Per-state array comparisons, including failures. |
| `invariants` | Requested conditional balance diagnostics. |
| `derivative` | Directional derivative diagnostic, or None when not requested. |
| `errors` | Retained evaluator/fixture failures. |
