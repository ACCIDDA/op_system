# Typed specifications

`compile_spec`, `normalize_rhs` and `validate_spec` accept a dictionary or a typed
model from `op_system.models`. Both give the same compiled system. A typed model adds
completion in an editor, type checking, and errors when it is built.

<!-- typed-specification -->
```python
from op_system import compile_spec
from op_system.models import CategoricalAxis, CoordShift, Transition, TransitionsSpec

spec = TransitionsSpec(
    axes=(CategoricalAxis(name="age", coords=("young", "old")),),
    state=("S[age]", "I[age]"),
    transitions=(
        Transition(source="S[age]", to="I[age]", rate="beta[age]"),
        CoordShift(
            coord_shift={"age": "young -> old"},
            apply_to=("S", "I"),
            rate="aging",
        ),
    ),
)
compiled = compile_spec(spec)
```

Use `ExprSpec` for a system given by equations, and `TransitionsSpec` for a system
given by flows. `Transition.source` and `ChainEntry.source` are written `from` in a
dictionary, because `from` is a Python keyword. Expressions stay strings.

`as_mapping` writes a model as a dictionary that `compile_spec` accepts, for example to
save it as YAML. A subclass may change a default; the compiler then uses the new value.

With mypy, enable Pydantic's plugin (`plugins = ["pydantic.mypy"]`) to pass values that
a model converts, such as a number for the rate of a chain.

## Check a dictionary

`parse_spec` returns the typed form of a dictionary, such as one read from YAML. One
`InvalidRhsSpecError` names every invalid field:

<!-- typed-specification-error -->
```python
from op_system.models import parse_spec

parse_spec({
    "state": ["S", "I"],
    "transitions": [{"from": "S", "to": "I", "rat": "beta"}],
    "axis": [],
})
# transitions[0].rate is required; transitions[0].rat is not a known field;
# axis is not a known field
```

`parse_spec` is stricter than `compile_spec`. It rejects keys that
`compile_spec` only warns about, and it checks fields that have no effect, such as the
`size` of an axis that also has `coords`. It does not check names that refer to
another block: a transition to an undeclared state is reported by `compile_spec`. Like the
models, it takes `None` for an unused `name` or `reactants`, which `compile_spec` wants
left out of a dictionary.

## JSON schema

An editor can check YAML or JSON files against the schema:

<!-- typed-specification-schema -->
```python
from pydantic import TypeAdapter
from op_system.models import SystemSpec

schema = TypeAdapter(SystemSpec).json_schema()
```

`SystemSpec` is also the type to use for a field of your own Pydantic model.

## What is typed

The entries of `axes`, `transitions`, `chain`, `kernels` and `operators` have their own
models. The entries of `constraints`, `impulses`, `gauges`, `observables`,
`parameters`, `state_metadata`, `initial_state` and `sparse_routing` are dictionaries,
and are checked when the specification is compiled.

The model of an operator follows from its `kind`: `AdvectionOperator` for `advection` and
`transport`, `JumpIntegralOperator`, `AxisKernelOperator`, and `CustomOperator` for any
other kind, such as `diffusion`, which a numerical engine interprets.

`kind` is optional, also in a dictionary. Without it, a specification with
`transitions` and no `equations` is of the kind `transitions`.
