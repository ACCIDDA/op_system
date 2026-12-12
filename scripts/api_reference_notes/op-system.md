## Constants and shared aliases

These entries supplement the generated callable and class reference. They are
module bindings, not configuration objects to mutate. No entry certifies model
accuracy, physical units, a solver or a backend performance advantage.

| Public name | Value and meaning |
| --- | --- |
| <span id="op_system.SUPPORTED_RHS_KINDS"></span>`SUPPORTED_RHS_KINDS` | Immutable tuple `("expr", "transitions")`: accepted RHS declaration kinds. |
| <span id="op_system.DEFAULT_ARRAY_BACKEND"></span>`DEFAULT_ARRAY_BACKEND` | Legacy default string `"numpy"`. The deprecated compilation selector does not choose the evaluator namespace; runtime input arrays do. This is not the list of qualified backends. |
| <span id="op_system.EXPERIMENTAL_FEATURES"></span>`EXPERIMENTAL_FEATURES` | Empty immutable set of advertised experimental feature names. It does not enable features. |
| <span id="op_system.AXIS_KERNEL_FORMS"></span>`AXIS_KERNEL_FORMS` | Immutable set `{"generator", "stochastic"}` of axis-kernel forms; matrix validation and orientation still apply. |
| <span id="op_system.JUMP_INTEGRAL_BOUNDARIES"></span>`JUMP_INTEGRAL_BOUNDARIES` | Immutable set `{"reflecting"}` of supported jump-integral boundary declarations. |
| <span id="op_system.JUMP_INTEGRAL_DIRECTIONS"></span>`JUMP_INTEGRAL_DIRECTIONS` | Immutable set `{"both", "down", "up"}` of jump-integral directions. |
| <span id="op_system.JUMP_INTEGRAL_FORMS"></span>`JUMP_INTEGRAL_FORMS` | Immutable set `{"matrix"}` of jump-integral kernel forms. |
| <span id="op_system.__version__"></span>`__version__` | Installed core distribution version string; provider distribution versions are independent. |
| <span id="op_system.NormalizedRhs"></span>`NormalizedRhs` | Shared union alias `ExprRhs \| TransitionsRhs`, returned by normalization. Inspect the selected record's fields; it is not a separate runtime constructor. |
| <span id="op_system.StateDict"></span>`StateDict` | Shared dictionary type alias mapping state-template names to their natural shaped arrays. It declares no copying, immutability, dtype conversion or additional leading batch dimension. Evaluator contracts determine accepted native arrays. |

The following example reads the actual bindings and evaluates a compiled model.
It leaves shared typing objects and constants unchanged. A derivative has state
units per unit time when the caller's state, time and rate units are consistent;
the compiler does not establish that consistency.

```python
import numpy as np
import op_system as ops

assert ops.SUPPORTED_RHS_KINDS == ("expr", "transitions")
assert ops.DEFAULT_ARRAY_BACKEND == "numpy"
assert ops.EXPERIMENTAL_FEATURES == frozenset()
assert ops.AXIS_KERNEL_FORMS == frozenset({"generator", "stochastic"})
assert ops.JUMP_INTEGRAL_BOUNDARIES == frozenset({"reflecting"})
assert ops.JUMP_INTEGRAL_DIRECTIONS == frozenset({"both", "down", "up"})
assert ops.JUMP_INTEGRAL_FORMS == frozenset({"matrix"})
assert isinstance(ops.__version__, str) and ops.__version__

normalized: ops.NormalizedRhs = ops.normalize_rhs({
    "kind": "expr",
    "state": ["x"],
    "equations": {"x": "-k*x"},
})
compiled = ops.compile_rhs(normalized)
state: ops.StateDict = {"x": np.asarray(4.0)}
derivative = compiled.pytree_eval_fn(0.0, state, k=0.5)
np.testing.assert_allclose(derivative["x"], -2.0)
np.testing.assert_allclose(state["x"], 4.0)
```

## Public record contracts

Field order follows the public record. Frozen records are shallow: caller arrays and
nested mappings are not universally copied or made immutable. Treat compiler-owned
structures as read-only. Shapes refer to declared layouts, and units remain caller
responsibilities unless explicitly annotated. Diagnostics retain failures; none of
these records supplies general scientific validity or uncertainty certification.

### ShapeGroup

| Field | Meaning and contract |
| --- | --- |
| `cells` | Count of cells sharing an expression shape. |
| `example_cell` | One representative expanded state name. |
| `example_expression` | Representative source expression; not a numerical solve. |
