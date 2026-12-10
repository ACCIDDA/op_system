# Run a small provider campaign

Use providers when a FlepiMoP configuration needs the compiler and numerical
engine. For standalone modelling, install `op-system` and `op-engine` directly.
The providers have GPL licenses and separate releases; each pins its exact core.
Installing a core does not install or register a provider.

This walkthrough uses the YAML and Python files in
`flepimop2-op_system/examples/`. They belong to development source containing the
walkthrough, but execute against the published packages below. Record the example
checkout commit as well as installed distribution versions.

| Distribution | Published-floor control |
| --- | --- |
| op-system / flepimop2-op-system | 0.12.0 / 0.12.0 |
| op-engine / flepimop2-op-engine | 0.10.1 / 0.10.1 |
| flepimop2 | 0.3.0 |
| Python / array path | 3.12 / NumPy CPU float64 |

```sh
uv venv --python 3.12 NEW_ENV
uv pip install --python NEW_ENV/bin/python \
  'flepimop2==0.3.0' 'flepimop2-op-system==0.12.0' \
  'flepimop2-op-engine==0.10.1' PyYAML
NEW_ENV/bin/python flepimop2-op_system/examples/transfer_campaign.py \
  flepimop2-op_system/examples/transfer-campaign.yaml NEW_OUTPUT
```

Both paths should be new. The script refuses an existing output directory. This
small scalar transfer control needs no GPU, JAX, Torch, inference library or
scientific input. The dependency resolver also selects NumPy and transitive
versions; retain `uv pip freeze --python NEW_ENV/bin/python` with the run.

## Follow the boundaries

The YAML selects `module: op_system` and `module: op_engine`. The framework's
public `system.abc.build` and `engine.abc.build` resolve the installed modules.
The names select providers, not an array backend.

The system declares transfer from `remaining` to `converted`, with per-capita rate
0.7 and initial population 10. Its parameter requests include `rate`, `population`
and `zero`: initial-state seeds are inputs too. The example checks the complete
requested-name set before constructing scalar `ParameterValue` objects with
`ResolvedShape()`. Shaped or time-indexed models instead need their declared
axes and complete requested buffers; do not reuse this scalar packing rule.

A bound system callback is checked against `(-7,7)` at `(10,0)`. The engine then
resolves the declared initial state and executes RK4 with maximum internal step
0.025 at the three requested output times. The retained trajectory has columns
`time`, `remaining`, `converted`. Independent exponential values and total mass
10 check the numerical output; a column shape alone would not qualify it.

`plan.json` records configuration/source hashes, exact versions, provider module
identities and parameter requests. The raw configuration and `trajectory.npy`
remain beside `control.json`. Inspect those artifacts before incorporating the
run into a larger campaign. Editing this manufactured model or its values also
requires updating its independent expected answer; it is not a general campaign
validator or an automatic scientific adequacy check.

## Keep framework generations distinct

This NumPy control passes on published FlepiMoP 0.3.0. It does not qualify native
Torch parameter values or the newer namespace-preserving simulator broker.
The provider development environments separately pin framework commit
`4b75ac5130f5942360cd668250d80e5b33182576`; those source contracts should not be
advertised as available on an entirely published-floor installation. Follow the
[engine compatibility guide](https://accidda.github.io/op_engine/dev/guides/model-class-qualification/)
for the distinct numerical and framework qualification lanes.

For larger fields, start with [operator contracts](operators.md),
[time tables](time-indexed-parameters.md) and [independent batches](batched-models.md).
Parameter layout, forcing boundaries and numerical policy remain explicit rather
than being inferred from this two-state demonstration.
