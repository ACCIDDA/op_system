# Changelog

Current and future changes to the `op_system` core are documented here. The
provider has an independent lifecycle and records its changes in
[`flepimop2-op_system/CHANGELOG.md`](flepimop2-op_system/CHANGELOG.md).
Historical entries through 0.9.0 describe the former shared release unit. Format
loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `axes` is optional in a shaped initial state: `"S[age, loc]": {shaped: S0}` has the axes
  of its key, in the same order. It is still required if the key selects a single
  coordinate (#446).
- `default_state_axes: [age, vax]` gives these axes to each entry of `state` without
  brackets. `S[age]` overrides them, and `S[]` is a state without axes. Without the key,
  a bare state stays scalar (#48).

### Changed

- Transitions models with sums compile much faster and use less memory. Each sum was
  written out for each cell, although the vectorized evaluation does not use that form.
  It is now written when `equations`, `equations_ir` or the full form of a reaction is
  read. With a sum over three axes in the force of infection, a model with 2,400 states
  compiles in about 0.1 s, before about 30 s. Equations and the errors at compilation
  stay the same (#456).
- The `rate` of an entry in `meta["transitions"]` keeps a sum as
  `sum_over(I[loc, age:b], age=b)`. It had one term for each coordinate. Axes inside the
  sum without a coordinate are those of the current cell, which is the one in `from` if
  both are pinned. **The structural
  identity and the diagram digest of models with a sum in a rate change**, because both
  contain this text (#456).
- `equations` and `equations_ir` of a transitions model are lazy sequences and not tuples,
  as for models of equations. Use `tuple(...)` where a tuple is needed. A model keeps more
  memory than before after all its equations are read (#456).
- A sum of a product over several axes is evaluated over one axis at a time where that
  needs fewer operations. **The last digits of results can change.** A force of infection
  over 60 locations, 20 ages and 3 groups takes about 0.6 ms with NumPy, before about
  47 ms. `compile_numba` now accepts such sums over several axes (#457).

### Fixed

- A parameter can have a name such as `U_buf` beside a state, alias or shaped parameter
  `U`, or `_cse0`. The evaluation used these names for its own arrays and read them in
  place of the parameter, so **results were wrong without an error** (#462). Names
  that end with `_op_system_buffer` are now refused.
- `compile_numba` accepts models in which a term has no axis left, such as
  `sum_over(beta[age:b], age=b)` in an equation of `S[age]`, or a single cell of a state.
  It raised Numba's `TypingError`. An operation that Numba cannot compile now raises
  `NotImplementedError`, as documented (#460).
- The options of `convolve_history` read the variable of a sum over a continuous axis as
  the value of the coordinate, as the signal does. In
  `integrate_over(convolve_history(W[z:v], kernel=gamma, window=v), z=v)`, the provider
  received the text `"v"` for `window`. It now receives an array that broadcasts against
  the signal. The variable of an axis with labels is refused there, because it has no
  value. The plain values of `kernel`, `interpolation` and `history_axis` remain names
  (#447).
- Two nested sums over one axis keep their variables apart if only an option of
  `convolve_history` reads both, as in `window=V[z:w] + V[z:v]`. The result was wrong
  (#447).
- Two history signals whose sums differ only in a filter or in `kernel` are separate
  signals. In `convolve_history(sum_over(U[a:b], a=b in [p]), kernel=g)` and the same
  with `[q]`, both had one signal id, so a provider mixed their histories. Texts of such
  sums, as in `signal_expr`, now contain the filter and the kernel (#456).
- An option of `convolve_history` in a sum can read the current cell, as in
  `sum_over(convolve_history(U[a:b], kernel=g, window=V[a]), a=b)`. Each cell got the
  option of one cell, without an error (#447).
- A named transition whose rate has a history operator is listed in `reaction_gaps` with
  the reason `history_rate`, and is no longer in `reactions`. Its `propensity_fn` always
  failed, although `reaction_gaps` was empty. `reaction_balances` therefore reports the
  transition as not covered (#454).

## [0.14.0] - 2027-01-01

This release fixes models that gave wrong derivatives, flows, history signals or
dependencies without an error. Check results from 0.13.0 and earlier if a model has one
of these:

- a sum whose body also reads the current cell or does not vary along the summed axis, a
  variable name used in two nested sums, also through an alias, or the bare variable of a
  sum over a continuous axis;
- equations or aliases that are written for single cells, or that read a fixed cell;
- transitions that pin a coordinate or leave out an axis of a routed state, `coord_shift`
  with a summed rate, or a coordinate with the name of an axis;
- two or more history signals, or a history signal in a sum;
- block functions from `factorize_axes`;
- a sparsity pattern from `dependency_structure`, which could leave out inputs.

Entries with **Results change** give the details. Some models are now refused, most of
them because they were computed wrongly. A few gave right results, such as a model with a
parameter that has the name of a sum variable. The structural identity of many models
changes, also where their results do not, so do not compare identities across this
version. Unknown keys in a specification now give a warning and will become an error.

- Fix aliases that read a fixed coordinate next to the current cell, such as
  `h[a]: M[a, s:x]`. The expanded texts of all cells had the bare `M[a, s:x]`, and each
  cell now has its own name, `M__a_p__s_x`. Where another alias read `h[a:p]` in a sum
  with a matrix diagonal `K[a:v, a:v]`, the derivative was wrong without an error.
  **Results of such models change**, and the written equations and structural identity of
  models with such aliases (#439).
- Fix a sum of a history signal and a matrix diagonal in an alias, such as
  `sum_over(convolve_history(M[a, s:x], ...) * K[a, a], a=a)`. Every term read the signal
  of the current cell, without an error. Each term now has its own signal. **Results of
  such models change** (#437).
- Compile more aliases and equations that read fixed cells next to the current one.
- Written-out sums name a cell of a parameter with one axis by its position, `b[0]`, as for
  matrices, and no longer `b__a_p`. This changes the structural identity of transitions
  models whose rate sums such a parameter.
- Evaluate sums of a one-axis parameter and a matrix diagonal, such as
  `sum_over(b[a:v] * K[a:v, a:v], a=v)`, which failed with a `NameError` (#440).
- Evaluate filtered sums with JAX arrays (#441).
- Fix the derivative of a model in which two equations over the same axes contain the same
  expression and one of them reads it inside a sum, such as `b[a]*S[a]` in
  `sum_over(b[a]*S[a]*K[a, a:v]*I[a:v], a=v)`. The shared array was broadcast along the
  summed axis, without an error if the axes have the same length. **Results of such models
  change** (#436).
- Fix sums whose body reads the current cell of the summed axis in one reference and
  the summed cell in another, such as `sum_over(k[age]*I[age:a], age=a)`. The current
  cell was summed as well, as if it were `k[age:a]`. A body that does not vary along
  the summed axis, such as `sum_over(g, age=a)`, was counted once instead of once per
  coordinate. Equations, transition rates, reaction propensities and history operators
  inside a sum were affected. **Results of such models change.** Sums with both indices
  in one reference, such as `C[age, age:a]*I[age:a]`, were right (#416).
- A bare axis inside a sum now has one meaning everywhere: the current cell if the
  result has this axis, and otherwise the cell of the innermost sum over it. For an
  equation or alias of a single cell, such as `f[age=old]`, it is the current cell only
  if the expression also reads the axis outside the sum, or next to the summed index.
  The variable of a sum can have any name, also that of an axis, of a coordinate or of
  the variable of another sum around it. The structural identity changes for
  some models with sums over their own axes, also where the results do not.
- Fix the normalized text of aliases and transition rates that sum over one of their
  own axes, and of matrices that two sums select. It used the diagonal of a matrix, the
  summed cell for the current one, or an undefined name. An index that a sum resolves
  stays in its place: `I[age, imm:X0]` instead of `I__imm_X0[age]`. Names of
  cells have the axis order of the declaration, also if the `axes` block has another.
  Also keep the parentheses in `a - (b + c)` and `a / (b * c)` (#417, #418).
- `dependency_structure` left out some inputs, so a sparsity pattern made from it could be
  wrong. It now lists what a model reads through an alias in the rate of a transition,
  such as `f[age]`, array parameters inside a sum, such as `k` in
  `sum_over(k[age:a]*I[age:a], age=a)`, and the states behind `sum_state()` and
  `sum_prefix()`. The status is `unsupported` if a name cannot be
  resolved. The report is also much faster for large models with aliases (#423).
- Fix transitions in a model with a coordinate that has the name of an axis, such as
  `U[a:a]` for the coordinate `a` of the axis `a`. A flow could read the summed cell
  instead of this coordinate, so **results of such models change**. The normalized text
  also wrote `U[a]` for `U[a:a]`, and the history signals `U[a:a]` and `U[a]` were taken
  for one signal (#426).
- Fix the index of a cell that replaced the summed cell of a sum `a=a`, with any
  coordinate names. **Results change** in two places: the propensity of a reaction that
  refers to one cell of an alias, such as `h[a:p]` for `h[a]: sum_over(U[a], a=a)`, and
  the derivative of a `coord_shift` along a whole axis with a rate such as
  `sum_over(k[a], a=a)`. The structural identity of these models changes too.
- `convolve_history` in a sum can read the summed cell with any variable, as in
  `sum_over(convolve_history(U[a:v], kernel=gamma, window=3), a=v)`. Only `a=a` compiled.
- Fix an alias inside a sum that uses the same variable name in a sum of its own, such as
  `h[a]: sum_over(M[a, s:v], s=v)` in `sum_over(h[a]*N[a:v, s:x], a=v)`. The cell of the
  alias was taken for the summed one, without an error. **Results of such models
  change**: derivatives for an alias in an alias, and reaction propensities. The structural
  identity of a model with transitions can change too (#432).
- Fix the ids of history signals. Every equation counted its signals from 0, so a provider
  got two different signals with one `signal_id`, and `body_eval_fn` returned only one of
  them. Each id now belongs to one record of `history_requirements`, in the whole model,
  and always has the same array layout. **Ids and
  the order of the records can change.** `block_history_eval_fn` and
  `block_body_eval_fn` are `None` if the block function would need other ids (#431).
- The variable of a sum over a continuous axis now has the value of the coordinate if it
  has no index, so `integrate_over(W[z:v]*v, z=v)` is the first moment of `W`. The
  compiled function read a parameter `v` that `param_names` did not list, while the
  normalized text had the coordinate. Over other axes, whose coordinates are labels,
  such a variable is now an error. **A model that gave a parameter, state or alias the
  name of a sum variable around it has other results or is refused**; give the sum
  another variable (#424).
- `param_names` of a model with transitions no longer has the cells of an array parameter
  that a rate sums, such as `k__age_old` next to `k`. The structural identity of these
  models changes.
- Write out the expanded form of an alias cell only when it is read. Normalizing large
  matrix products needs much less time and memory.
- Fix the text in `aliases` of a normalized model with transitions. It could be the text of
  another expression, and differ from run to run. The same could happen in a pickled or
  copied model of any kind. Results were not affected.
- Add typed specifications in `op_system.models`. `compile_spec`, `normalize_rhs` and
  `validate_spec` accept an `ExprSpec` or a `TransitionsSpec` as well as a dictionary,
  `parse_spec` checks a dictionary and names every invalid field, `as_mapping` writes
  a model as a dictionary, and `SystemSpec` gives a JSON schema (#59, #27). `kind` is
  now optional for a specification with `transitions` and no `equations`.
- Add typed models for the entries of `operators`. `parse_spec` now finds unknown keys and
  invalid fields there, and the compiler uses the same rules. It names all invalid fields
  of an operator at once, and checks `velocity`, `rate`, `direction` and `kernel` also for
  kinds that it does not know, such as `diffusion`. `operators` given as a tuple was not
  checked at all; it is now read like a list (#422).
  Numbers, spaces and unset fields of an operator are written the same way for all kinds,
  so the structural identity of a model with, say, `rate: 2` for `diffusion` changes.
- Accept declared states with axes in `apply_to` of an operator, as `S` or `S[x]`. Only
  states without axes and written-out cells were accepted, so an operator could not be
  limited to some of the states that have its axis. The descriptor lists every cell once.
- Refuse `factorize_axes` for an axis whose blocks have different equations, or whose
  equations read a cell of a fixed block by name, such as `S__loc_a`. The block
  function was built from the first block and used for all, so it was wrong for the
  others; `eval_fn` was right. Blocks must be written the same way, also in aliases
  that no equation uses (#413).
  A name in `factorize_axes` that is not a declared axis, or a value that is not a list,
  is also an error now. It was ignored.
- Fix normalized equations that kept a reference to an alias in some cells, at random.
  Cells with a reduction and an alias could be affected, and normalizing the same model
  again could give different text. A cache looked up an expression by the memory
  address of one that had been freed.
- Reject a routing transition (`axis:alias`) that pins another axis on one side only,
  such as `S[age:s, loc=a]` to `R[age:t, loc]`. It was accepted and added or removed
  the flow once per coordinate, so the total was not conserved. With `sparse_routing`,
  a pin on the target only was correct and is now rejected too; write one transition
  per source coordinate instead. Pins on an axis with a single coordinate stay
  allowed (#410).
- Fix compiled functions that disagreed with the normalized equations when the cells of
  one state or alias have different equations. Only the first and last cells were
  compared, or only the first when states share a subexpression, so a different cell
  in between was silently dropped. A reference to a fixed cell was also read as "the
  current cell". Affected were equations written cell by cell, aliases for single
  coordinates such as `f[age=y]`, and transitions that pin a coordinate, such as
  `C` to `R[age=m, loc]`, which removed the flow from `C` without adding it to `R`.
  A sum that lists every cell of a state, and some of them twice, counted each cell
  once. **Results of such models can change.** Many pinned transitions that failed to
  compile now compile. A history operator that reads another fixed cell, such as
  `convolve_history(T__s_y, ...)` in the equation of cell `z`, is refused. The
  structural identity changes for models with aliases for single coordinates (#412).
- Reject a routing transition (`axis:alias`) whose `from` or `to` does not select
  all axes of its state. A target that omitted an axis, such as `P[age:t]` for
  state `P[age, loc]`, was accepted and added the whole flow to every cell of the
  omitted axis, so the total was not conserved. An undeclared state or coordinate in
  a routing transition raises `InvalidRhsSpecError`, not `KeyError`.
- Check the selectors of explicit `reactants` in every transition. They must name
  declared states and coordinates, and select all axes of the state in declaration
  order. This was only checked for a transition with a `name`; the error now gives
  the transition's place in the specification, such as `transitions[0]`, instead of
  its name (#407).
- Validate transitions that use `coord_shift` with a Pydantic model. Valid entries
  expand to the same transitions. An error now lists every invalid field and names
  the entry, such as `transitions[2].coord_shift.step`. An invalid `name` is
  rejected instead of ignored, as for other transitions, and so are invalid
  fields of `catalysts` for states that are written cell by cell. `apply_to` and
  `catalysts` may be tuples, spaces around the axis name are ignored, and
  `rate: null` means no rate (#59).
- Validate the `kernels` block with a Pydantic model. Normalized kernels are
  unchanged. An error now lists every invalid field of a kernel, including every
  missing parameter of its form, and an invalid `name` is reported as
  `kernels[0].name`, not `transitions[0].name` (#24).
- Validate transitions that name `from`, `to` and `rate` with a Pydantic model.
  Accepted transitions and their output are unchanged. An error now lists every
  invalid field of a transition. Errors about a field, an unknown state or routing
  name the entry of the specification, such as `transitions[2]` or `chain[0].entry`;
  the number was wrong after an entry with `coord_shift` and for chains. An entry
  that is not a mapping raises `InvalidRhsSpecError`, not `TypeError` or
  `ValueError` (#21).
- Report an undefined axis in a transition's `from` or `to` selector, such as
  `R[agee]`, with an `InvalidRhsSpecError` that names the transition and the axis.
  It raised a bare `KeyError`, or for some routing transitions (`axis:alias`) passed
  `normalize_rhs` and failed in `compile_spec` with an unrelated message.
- Validate the `chain` block with Pydantic models. Expanded stages, equations and
  transitions are unchanged. An error now lists every invalid field of a chain
  instead of only the first, and an invalid chain `name` is reported as
  `chain[0].name`, not `transitions[0].name` (#26).
- Validate the `axes` block with Pydantic models, one for categorical and ordinal
  axes and one for continuous axes. Normalized axes are unchanged. An error
  now lists every invalid field of an axis instead of only the first; rules that
  compare fields, such as unique coordinates, are checked once each field is valid.
  `measure: null` means no measure, as for the other optional fields. A number too
  large for a float raises `InvalidRhsSpecError` instead of `OverflowError` (#23).
- Warn with `UnknownSpecKeyWarning` when a specification contains a key that is
  not recognized at its location, naming its location and the closest valid key. Such keys were ignored,
  so a misspelled `impulses` block or axis `spacing` changed the model without a
  message. `validate_spec(...).warnings` and `python -m op_system.validate` list
  the same messages and do not fail because of them. A later release will raise an
  error; remove such keys now, or filter the warning while migrating (#400).
- Reject a fractional chain `length`, and a fractional axis `size` when it is used
  to generate coordinates. Both were truncated, so
  `size: 5.7` gave five points (#400).

- Assemble shaped flat RHS outputs with the Array API `concat` operation instead of NumPy's `concatenate` name. Add a required test-only strict namespace slice for flat/structured RHS, shaped parameters and observables in float32/float64 under standard revisions 2024.12 and 2025.12; this does not qualify AD, JIT or accelerators (#398).

## [0.13.0] - 2026-12-31

- Accept `np.logaddexp(a, b)` in compiled expressions, retaining the native
  array backend's stable log-sum evaluation and derivatives.

- Inventory core/provider exports, owned methods and public records; enforce
  complete reference fields, actual guide execution and rendered public filtering.

- Check observable and recorded-state-map reference fields against their public
  records and execute the actual guides against independent values.

- Document root constants and shared aliases on the generated API page, with
  stable anchors and an executed model-evaluation example.

- Type the history IR-lifting callback and validated state indexing boundary
  without converting native arrays or tracing-time values.

- Export the structural `HistoryProvider` protocol and use it at core/provider
  history evaluation boundaries, preserving native values and caller-owned storage.

- Document every equation-export record field and execute the natural/declared
  coordinate guide with annotation and view-identity controls.

- Add a prominent worked-vignette route for model representations, routing
  controls, equation export and provider walkthroughs.

- Illustrate ordered static routing buffers, initial fluxes and conserved linear
  trajectories with source-bound vector exports and independent equation checks.

- Refresh core/provider README status, badges and workflow links; organize user
  documentation around tasks and distinguish released from development source.

- Add an executable published-floor provider campaign and render mathematical
  expressions in the connected representation guide.

- Connect natural, log and gauge-fixed model views in an executable, independently
  checked representation guide; expose rendering and routing in task navigation.

- Accept fixed declared coordinates in shaped-parameter references, such as
  `K[age,g:v]`. These previously failed to compile.

- Add opt-in ordered static routing supports with exact edge-buffer shapes,
  retained structural identity and NumPy/JAX/Torch equation/AD controls. Dense
  routing remains the default; bounded linear routes use existing masks.

- Export explicit declared scalar log-coordinate equations and compiled gauge
  anchors, with coordinate definitions, transformed outputs and independent
  parser/TeX controls. Natural-coordinate rendering remains the default.

## [0.12.0] - 2026-12-09

### Added

- Expand bounded compact routing and axis-wide shift diagrams, retaining routing
  names and explicit absorbing losses. Diagram edge targets may now be `None`
  for external loss; source-only inputs retain their existing convention.

- Add `op-system diagram` and `python -m op_system diagram` for bounded DOT
  export from raw JSON or optional safe YAML inputs, with existing-file refusal.

- Export bounded deterministic compartment-flow diagrams as structured records
  and Graphviz DOT, retaining unnamed/source-only transitions, axis cells and
  chain stages; refuse unsupported additional dynamics (#49).

- Export bounded natural-coordinate typed-IR equations, aliases and scalar
  observables as deterministic LaTeX with a source identity, symbol annotations,
  coordinate labels and declared scaling actions. Reject unsupported model
  contributions instead of silently omitting them; independent parser/value
  and TeX document checks qualify the initial rendering contract (#361).

### Fixed

- Restore provider trusted-publisher compatibility by selecting independent core
  or provider pipelines in `release.yaml`; provider releases skip core uploads
  and reject core documentation deployment.

## [0.11.0] - 2026-12-08

### Added

- Compile opt-in static `impulses` with disjoint named-axis selectors and
  simultaneous add/multiply/set state maps. Publish immutable times, map-only
  parameter layouts and native NumPy/JAX/Torch evaluators; include schedule
  definitions in structural identity and trusted pickle reconstruction.
  Maps return the right-continuous post-event state. Table-driven schedules,
  automatic balance verification and state-triggered events remain deferred
  (partial support for #353).

### Fixed

- Bind bare state names as well as state buffers in vectorized evaluators, so
  factorized transition models support scalar block PyTree evaluation and
  JAX `jit(vmap(...))` without a missing-state `NameError` (#357).
- Remove stale untyped-import suppressions now that current `array-api-compat`
  releases publish typing metadata.
- Bind continuous-axis quadrature weights when evaluating a reaction
  `propensity_fn`, so a rate that integrates over a continuous axis (an
  `apply_along` reduction over a continuous axis, with the default or explicit
  `kernel=integrate`) no longer fails with `NameError: _op_system_weights` in
  hybrid and CTMC engines. The RHS was unaffected (#365).

## [0.10.0] - 2026-10-23

### Fixed

- Preserve JAX reverse-mode gradients for held time-indexed parameters inside
  solver loops by avoiding a nested `searchsorted` loop for `previous`
  interpolation. Retain a dedicated solver-scan regression check.

- Preserve gradients of already-native shaped Torch parameters, vectorized time
  and state-coordinate buffers on minimum supported Torch. Avoid the older
  compatibility conversion that detaches existing tensors; preserve dtype/device.
  Require the complete minimum-Torch backend checks with zero skips.

- Scope prepared template substitutions to their normalization batch, releasing
  expanded model mappings and respecting shaped-parameter exclusions. Preserve
  batch reuse while removing the process-global identity cache.

- Avoid general NumPy broadcasting for ordinary buffers already at the required
  shape, preserving read-only views, aliasing and input mutability. Keep other
  shapes, subclasses and namespaces on the existing broadcast path.

- Keep generated scalar equation/derivative constants on the state's device and
  retain differentiable native time bindings, including minimum supported Torch.

### Added

- Add explicit optional JAX/Torch state JVP and transpose/VJP adapters for
  compiled RHS and scalar/array observables, preserving source and input layouts.
  Qualify independent nonlinear products, native transforms and outer gradients;
  reject operator/history/gauge execution. Retain CPU startup, warm and RSS
  comparisons without changing defaults or claiming universal memory savings.

- Export bounded conservative dependency rows from retained compiler IR without
  numerical derivative construction. Retain pinned selectors, reductions,
  buffer-parameter and grouped-observable layouts, source identity and immutable
  existing block proofs. Unsupported coverage remains distinct from empty rows.

- Cache validated scalar RHS and latent-observable expression functions with
  explicit runtime bindings, sharing the vector evaluator helper and preserving
  inspection code. Qualify strict current-Torch FX capture alongside the existing
  minimum eager/AD contract; retain paired eager scalar-latency costs.

- Add an explicit optional CuPy CUDA 12 installation extra and ten device-gated
  compiler contract cases. The required CuPy command checks CUDA execution and
  rejects skips; standard CPU-suite skips do not constitute GPU qualification.
  Allow retaining required-backend JUnit reports for device evidence.

- Add explicit optional NumPy CPU lowering with one eager homogeneous native
  signature, reusable packed state/parameter layouts and bounded source emission.
  Qualify float32/64 values, input/error contracts and independent/coupled models
  against the handwritten oracle; retain cold compilation, packing and memory costs.

- Add opt-in NumPy Python-call profiling to the existing correctness-gated
  hierarchical harness. Keep profiled workers separate from latency samples and
  retain reviewed effective affinity/thread-pool records.

- Export canonical typed IR envelopes with guarded readonly decoding and the
  existing structural model identity. Add bounded scalar state/parameter and
  observable derivative matrices with native NumPy/JAX/CPU Torch evaluation,
  conservative dependencies, dense actions and Julia expression exports with
  explicit bindings. Keep unsupported tensor/operator/history/gauge compositions
  and external-tool rank qualification explicit.

- Add opt-in schema-1 structural model manifests and SHA-256 references for
  guarded downstream provenance. Preserve ordered layouts, typed IR, constants,
  observables, operators and gauge/coordinate options; intern shared trees
  without materializing deferred scalar IR. Keep runtime values/settings and
  Python equality/hash behavior separate (#328).

### Changed

- Separate the MIT-licensed core and GPL provider release lifecycles. Core
  releases now build and publish only `op_system`, exclude the provider tree
  from both core artifact formats, and deploy release documentation from the
  release tag. A future provider release requires a separately reviewed
  provider workflow and namespaced tag.

### Documentation

- Record compiler/backend execution choices, structural identity and derivative/export
  boundaries, representative baseline requirements and the deferred Rust IR experiment.

- Replace issue and pull-request breadcrumbs in guides and API docstrings with
  current behavior, named interfaces and explicit limitations.

- Show an executable flat-state/subgroup-axis adapter connecting the log-state
  view to OP Engine's deterministic core interface. Keep callback layout and
  decoded output-axis requirements explicit; runtime APIs are unchanged (#314).

## [0.9.0] - 2026-10-19

### Added

- Request mixed identity/log deterministic state coordinates with
  `state_metadata` and an explicit `coordinate_view()`. Compile the chain rule,
  cancel supported exact multiplicative factors before division, encode initial
  states without floors, decode natural observations and retain native domain
  flags. Flat, shaped and independent block evaluators preserve physical-model
  contracts; separate operator/history composition is explicitly unsupported.
  Checked examples explain balance errors, representability, tolerance changes,
  derivative metadata and natural stochastic jumps (#314).

- Declare shared positive scaling gauges; report seeded finite covariance/output
  checks, optional rational homogeneity detection, ranks and parameter invariant
  monomials. Scalar anchor maps bind parameters across evaluators, record native
  domain flags and retained group coordinates, and survive pickling. CLI summaries
  distinguish the reported action from structural identifiability. Preset initial
  states and unsupported operator/history/table contracts are rejected during
  fixing/analysis as documented; gauge-fixed stochastic exports fail closed
  until a jump-process scaling contract exists (#313).

- Lower single-axis unweighted, unfiltered rectangular kernel products to
  native matrix-vector operations, including vector products and named-axis
  transposes. Add a two-axis example, independent NumPy/JAX/CPU Torch checks,
  a generated figure/table and an optional size-sweep benchmark (#312).

### Changed

- `StateDeclaration` appends the `scale` field, defaulting to `identity`. Existing
  four-argument construction still works; consumers unpacking the record as a
  four-item tuple must use attributes or handle the added field (#314).

- Cache expression functions for vectorized flat/PyTree evaluation, binding
  fresh arguments without runtime `eval` per alias or equation. Preserve the
  scalar fallback and expose the original generated code to internal plan
  inspection tests. Lower elementwise `np.where` through typed IR and document
  its eager branch evaluation (#312).

### Documentation

- Render the complete kernel-product and scaling-gauge example includes, using
  attributed Python fences so formatting preserves the include directives.

- Align package summaries with spatial, nonlocal and reaction support, and state
  the alpha development stage separately from public release availability.

- Simplify introductions and feature descriptions, removing promotional phrasing
  and separating supported interfaces from numerical and scientific claims.

- Clarify the scope across PDE/structured fields, nonlocal operators, ODEs and
  stochastic reaction contracts. Map model classes to numerical consumers and
  label the compartmental examples as individual cases.

- Illustrate the executable transfer-model vignette with a numerical figure,
  generated drift/population table and retained plotting inputs. Check source,
  data and export identities in the docs build; keep plotting optional.
- Audit current capabilities against public APIs; correct scope and limitations,
  add executable workflow examples and public API doctests, and document their
  CI and optional-dependency checks. No runtime API or dependency changes.


## [0.8.0] - 2026-10-19

### Added

- Reactions expose `resolved_propensity_fn` for consumers that have explicitly
  replaced time tables with current-time slices, their consumed table axes,
  explicit-time dependence, and per-reaction verified `independent_axes`.
  Certificates require declared `factorize_axes` and preserve source/target
  coordinates and propensity locality before deterministic cancellation.
  The provider merges mixing kernels into both callbacks. Ordinary callbacks
  retain their scalar-time interpolation contract (op_engine #241).


- `initial_state` accepts a literal finite number (`"C[loc,age]": 0.0`) as a
  constant initial value broadcast over the selected cells, so cumulative
  counters need no zero seed table. Entries are stored as floats in
  `meta["initial_state"]`, the provider requests no parameter for them, and the
  op_engine engine consumes them unchanged. Booleans, `nan` and `inf` are
  rejected; string and `shaped` entries are unchanged (#303).

- `reaction_balances` exports exact integer coordinate-sum identities for fully
  represented named scalar unit transfers, with explicit external source terms,
  scientific declarations and applicability assumptions. Immutable reports
  retain original omissions and withhold all laws for unsupported dynamics,
  layouts or known metadata conflicts. Native RHS checks cover NumPy/JAX/CPU
  Torch in both precisions; weighted spatial/operator balance extensions remain
  outstanding on #295. Compiler storage and runtime evaluators are unchanged.

- Optional named `observables` compile independent state/parameter/time
  expressions, declared-node samples, counters, unweighted sums and explicit
  physical integrals into native flat/PyTree evaluators. Read-only compiled
  metadata exports output shapes/coordinates, direct dependencies and applied
  measures. Observable-only parameters leave RHS binding requirements unchanged.
  NumPy/JAX/CPU Torch qualification covers the initial arithmetic/exp, indexing,
  broadcasting and reduction paths; numerical time/mesh adapters remain consumer
  responsibilities (#294).

- Optional `state_metadata` declares counts, cell mass, densities/concentrations
  and extensive cumulative counters. Axes can declare aligned counting, cell
  or point-quadrature measures. Read-only `CompiledRhs.state_meta`/`axis_meta`
  export immutable records with unknown annotations retained as unknown.
  Nonuniform cell-volume examples distinguish physical integrals from existing
  point quadrature and unweighted `sum_state()`; metadata leaves equations and
  reductions unchanged (#293).

- Optional `parameters` declarations validate support, units, descriptions and
  fixed/free annotations for inferred scalar, shaped and time-varying RHS
  parameters. Compiled `param_meta` exposes immutable records without binding
  values or changing numerical behavior (#292).

- Readiness coverage audit maps axis/reducer/transition/provider/error contracts
  to existing regression suites, adds independent values for every generated
  kernel form and provider injection, and checks empty-axis boundaries (#29).

- Terminology guidance distinguishes runtime array namespaces from numerical
  engines and framework providers. Compiler keyword compatibility is preserved;
  no compile-time `array_backend` configuration is introduced (#79).

- Runnable YAML model guide covers states/seeds, hazards versus absolute
  inflows, categorical/ordinal/continuous axes, mixing orientation, syntax,
  operators and the reserved constraint boundary. Exact SEIR snippets run
  against independent cell flows in source and installed-wheel tests (#45).

- Required installed-provider typing qualification verifies the shipped
  `py.typed` marker, public state/stepper types, and rejection of invalid state
  arguments. Clean-wheel tests and a dedicated CI job run the downstream check;
  provider source typing remains isolated from the core environment (#60).

- Required backend regressions verify local alias and shaped-parameter behavior
  after block stripping in expression and transition models. Independent cell
  flows check flat, structured, and block evaluation on NumPy, JAX, and CPU Torch
  in both precisions; positional parameter-index regressions cover either block
  axis position and protect the previously implemented fixes (#170).

- A correctness-gated hierarchical benchmark compares handwritten and generated
  NumPy/JAX/CPU Torch RHS layouts over independent and coupled group variants.
  Isolated serial workers separate normalization, code generation, JAX
  compilation, and warm evaluation, emitting dimensions, agreement, timings,
  memory, and provenance as JSON. Small correctness cases are mandatory backend
  checks; larger timings remain opt-in through `just benchmark` (#265).

- Root contribution and citation guidance covers clean development setup,
  compiler/provider boundaries, baseline and required backend checks, installed
  wheels, support, and shared releases. `CITATION.cff` preserves existing package
  attribution and the verified release URL; `just citation` checks its schema
  and metadata locally, in CI, and before releases. The archive guide records
  the identifier audit and software-paper deposit plan without inventing a DOI
  or preferred paper citation (#266).

- `qualify_rhs` compares named state/parameter fixtures against independently
  supplied equations through flat, structured, and available block evaluators.
  Reports include tolerances, finite values, shapes/dtypes, and agreement
  diagnostics; conditional `InvariantCheck` callbacks and optional JAX state
  directions add balance and derivative checks. Unavailable block layouts,
  wrong references, and callback failures are reported explicitly without
  changing structural validation or normal RHS evaluation (#264).

- Required core compiler qualification jobs install NumPy, JAX, and CPU
  Torch explicitly and reject missing or skipped backend tests. A synthetic
  hierarchical model checks flat, structured, and valid block evaluation
  against independent equations, dtype/shape/namespace preservation, JAX
  jit/vmap/directional derivatives, and CPU Torch autograd. Coupled groups
  are rejected when declared independent. See `just qualify` and the backend
  capability guide; optional runtime extras remain optional (#263).

### Fixed

- Reaction callbacks reject undeclared state dimensions with a reaction/state
  shape diagnostic rather than expression-dependent broadcasting or a misleading
  missing-name error. Explicit replicate axes remain supported (#306).
- Each reaction binds only the shaped and time-varying parameters referenced by
  its lowered, alias-expanded expression. Unrelated reactions no longer
  interpolate time tables; interpolation policies and endpoint semantics are
  unchanged, and no mutable parameter cache is introduced (#305).


- The authoring guide now states that omitted/null transition destinations are
  unsupported. Executed examples qualify open-loss expression equations and
  explicit loss compartments, including their different total/reaction-export
  semantics; the compiler's supported schema is unchanged (#297).

- README YAML flow collections quote bracketed state/reactant selectors, so
  examples load with a standard YAML parser before compiler validation. Source
  and installed-wheel suites parse every README YAML fence (#286).

- Shared citation metadata records `GPL-3.0-or-later` for the provider, matching
  its existing source grants, alongside core MIT. Citation validation rejects
  license drift; this corrects metadata without changing either grant (#275).

- Vectorized continuous reductions construct quadrature weights through the
  runtime Array API, using the floating state dtype/device. This fixes CPU
  Torch evaluation and float32 promotion on NumPy/JAX; analytic mixed-axis
  integration regressions are required backend qualification (#283).

- `sum_state()` lowers on the vectorized path and totals declared buffers
  through native reductions in flat, structured, and reaction evaluation.
  Totals exclude aliases/parameters and refresh per call. Global totals reject
  invalid block factorization; README chain examples distinguish the generated
  prefix from a separately declared base compartment (#260).

- Untyped RHS literals and constant aliases inherit the floating state dtype
  in flat, structured, and block assembly instead of using backend integer or
  default-float precision. Native typed values remain unchanged; required CPU
  regressions cover both precisions and zero state Jacobians (#277).

- Provider `erfc` mixing kernels construct float64 matrices with the standard
  complementary error function instead of calling the unavailable `numpy.erfc`.
  Independent value regressions cover scaled distances and positive tails (#274).

- Mixed selectors in compatibility template substitution retain explicitly
  bound coordinates when substituting wildcard axes, instead of collapsing a
  partial selector to a cell name. Required CPU backend regressions qualify
  nested typed-IR alias reductions over all state axes in both precisions;
  selector guidance distinguishes modern colon expressions from legacy string
  substitution (#113).

- Raw equations, transition rates, and alias bodies reject bare references to
  templated state bases during normalization, with context and an indexed-form
  suggestion. This prevents compile-success/runtime-NameError failures without
  changing valid scalar/indexed references or generated block symbols. Cached
  IR is inspected once per distinct raw expression before expansion (#259).

- Generated axis reordering and vectorized assembly use Array API
  `permute_dims`, fixing Torch evaluation of reordered axes and reducers
  that previously called NumPy-style `transpose` (#263).
- Axis-indexed expression normalization builds state membership, expanded
  equation lookup, and coordinate-position maps once rather than repeating
  full scans for each cell. Alias inlining uses the mapping's keys view
  instead of rebuilding the expanded alias set. Coordinate order, explicit
  cell equation precedence, shaped parameters, and validation errors are
  preserved; transition normalization shares the coordinate maps (#267).

## [0.7.0] - 2026-10-06

### Added

- `reactants: auto` on a named transition, and `catalysts: auto` on `chain`
  and `coord_shift` entries, infer a reaction's molecular reactants from its
  alias-inlined rate. The result is the consumed source at order one plus
  each state factor at its integer power, with `reactants_complete=True`.
  Inference covers rates that are a single product of states (mass action,
  density dependence, first-order flows) (#255).
- For a `reactants: auto` rate that is not a single product of states, such
  as a frequency-dependent force of infection, `CompiledReaction` publishes
  `dependencies` (every state selection the propensity reads, with one pinned
  entry per coordinate of a reduction), `propensity_order` (a structural
  bound on `sum_i |d log a / d log x_i|`), and `dependencies_complete=True`.
  `reactants_complete` stays false on these reactions, so consumers that
  predate the fields refuse adaptive tau-leaping. Subtraction, negation,
  other functions of a state, symbolic powers, and history operators raise
  `InvalidRhsSpecError` naming the construct (#256).

### Changed

- When `reactants` (or `catalysts`) is omitted and the rate reads no state,
  the consumed-source reactant is complete: `reactants_complete=True`.
  Nothing else can then be a reactant, so first-order flows and constant
  aging or chain rates no longer block adaptive tau-leaping. Rates that read
  state keep `reactants_complete=False`. Parameters are assumed not to depend
  on the state (#255).

### Fixed

- A transition rate that names an axis-less alias by bare name (`rate: lam`
  with `aliases: {lam: ...}`) now inlines it into the reaction propensity, as
  bracketed aliases already were. This includes axis-less aliases used inside
  other aliases' bodies. Previously the reaction compiled with no gap and its
  `propensity_fn` raised `NameError` when evaluated. A rate that still names
  an alias after inlining (one on a reference cycle, or a templated alias
  referenced by bare name) is now reported as an `unresolved_alias` reaction
  gap instead of publishing a propensity that cannot be evaluated (#254).

## [0.6.0] - 2026-10-02

### Added

- `coord_shift` accepts an axis-wide form,
  `{axis: age, step: 1, rate: ..., boundary: absorb|stay}`. It shifts every
  coordinate of one axis in a single entry instead of `n - 1` pairwise
  entries. Rates read the source coordinate. Each `apply_to` state lowers
  once through matrix routing, with cell values equal to the pairwise form;
  a 240-bin, four-state chain compiles in tens of milliseconds instead of
  seconds. Named entries publish one templated `CompiledReaction` per state.
  The new `offsets` field gives the shifted axis and its step, and
  off-axis destinations either leave the system (`absorb`) or never fire
  (`stay`). `boundary` has no default (#238).
- Time-indexed parameters support opt-in right-continuous hold interpolation
  with `time_interpolation: previous`, retaining linear interpolation by
  default. Flat, PyTree, block, and reaction evaluators share the policy;
  compiled metadata and provider options expose the immutable time coordinates
  and forcing breakpoints. Single-coordinate time tables remain constant (#240).
- `CompiledRhs.reaction_gaps` and the provider's `reaction_gaps` option list
  every transition that has no compiled reaction artifact. Each `ReactionGap`
  gives its spec origin (including `chain:` stages), name, selectors, and a
  reason (`unnamed`, `target_axis_not_on_source`, `rate_axis_out_of_scope`,
  `unsupported_layout`, `compile_failed`, or `expr_spec`), so reaction-only
  consumers can refuse to drop dynamics silently (#244).
- Axis-less states compile on the vectorized path as 0-d templates. Scalar
  and mixed scalar/templated transitions models publish reaction artifacts,
  `template_shapes` (with `()` for axis-less states), and a PyTree evaluator;
  axis-less history specs gain `history_eval_fn`. `CompiledReaction` gains
  `to_full_axes`, the target template's axis order, for reactions between
  templates with different axes (#246).
- `chain:` transitions publish reactions named `{base}_entry`,
  `{base}_advance_{k}`, and `{base}_exit`, and named pairwise `coord_shift`
  entries publish `{name}_{state}`. Chains (`entry.catalysts`, `catalysts`)
  and both `coord_shift` forms (`catalysts`) declare reactants beyond the
  consumed source, so the generated reactions can be complete for adaptive
  tau-leaping (#247).
- Routing (`X[imm:i] -> X[imm:j]`) and target-only fan-out
  (`I[age] -> X[age, imm:j]`) transitions publish reaction artifacts. The
  routed target coordinate is a trailing propensity dimension listed in the new
  `CompiledReaction.routed_axes`; each channel moves one unit from a source
  cell to one target coordinate. Same-slice routing masks its no-op diagonal,
  so a generator's negative diagonal never becomes a hazard (#248).

### Changed

- Specs with no axes now have a vector plan: `template_shapes` (all `()`) and
  `pytree_eval_fn` are populated instead of `None`. Their `eval_fn` keeps the
  scalar evaluator and its diagnostics (#246).
- `coord_shift` entries reject `reactants`, which pairwise entries previously
  ignored; declare extra reactants as `catalysts` (#247).
- Models using `chain:` or named pairwise `coord_shift` entries publish more
  reactions than before, because the generated transitions are now named
  (#247).

### Fixed

- A target-only fan-out from an axis-less source (`from: I`,
  `to: X[imm:j]`) compiled but failed at evaluation with an undefined axis
  name, and had no PyTree evaluator (#245).

## [0.5.0] - 2026-09-27

### Added

- The Flepimop provider now publishes normalized `axis_types` alongside axis
  labels and coordinates, so engine providers can distinguish categorical,
  ordinal, and continuous numerical semantics without guessing (#234).
- `jump_integral` now has portable conservative semantics: a mandatory
  row-source/column-target matrix rate density, explicit `up`/`down`/`both`
  masking, target quadrature on continuous axes, and reflecting/truncated
  boundaries. Public Array-API reference assembly, RHS, and eager value
  validation functions give engine providers one conformance target (#216).
- Advection and transport operators accept a normalized optional `direction`
  (`increasing` or `decreasing`) so a non-negative dynamic coefficient can
  carry explicit orientation without provider-side expression parsing. The
  public contract now defines velocity sign relative to coordinate order and
  upstream/downstream behavior for absorbing, reflecting, and periodic
  boundaries (#225).
- Numerical namespace discovery now uses `array-api-compat` through one
  public `op_system.array_namespace` helper. Compiled flat and PyTree RHS
  functions and the reference axis kernels therefore accept raw PyTorch
  tensors while preserving autograd, alongside existing NumPy and JAX
  concrete/traced behavior. PyTorch remains optional through the `torch`
  extra (#227).

### Fixed

- `flepimop2.system.op_system.__version__` now comes from installed
  distribution metadata instead of a stale hard-coded value. Direct imports
  from an uninstalled source tree use the explicit `0+unknown` sentinel (#231).

## [0.4.0] - 2026-09-26

### Added

- Named transitions publish provider-neutral `CompiledReaction` artifacts
  through `CompiledRhs.reactions` and the flepimop2 `reactions` system option.
  Each artifact carries a namespace-preserving propensity callback plus typed
  source, destination, free-axis, summed-axis, destination-pin, and source-pin
  metadata. This covers ordinary, source-only, point-to-point pinned, and
  collapse-to-fixed-target reactions; propensity expressions support mixing
  kernels, time-varying parameters, reductions, and nested aliases (#185,
  #187, #188, #191, #192, #194, #195, #196, #201).
- Operators can declare the axes of array parameters they consume in
  `kernel.param_axes` (for example an `[imm, imm]` generator or a `[time]`
  routing series). `flepimop2-op_system` requests those names with the
  declared axes; undeclared names stay scalar requests (#204).
- `axis_kernel` operators move mass along one axis with a matrix-valued
  parameter instead of one coordinate-pinned transition per coordinate pair,
  whose compile cost grows with states times transitions. `kernel.form` is
  `generator` (rows sum to zero, scaled by `velocity`) or `stochastic`
  (row-stochastic redistribution of a flux, optionally tied to a `transfer`
  between two coordinates of another axis). Specs are validated at
  normalization, and `axis_kernel_generator_rhs`,
  `axis_kernel_redistribute`, and `validate_axis_kernel_matrix` provide
  shared backend-agnostic reference semantics for engines (#206).
- `op_system.validate_spec` returns a `ValidationReport` instead of raising:
  per-stage status (normalize, compile, vectorize), errors, compile-cost
  drivers (expanded states, coordinate-pinned transitions, operators),
  consumed parameters with their axes (including operator
  `kernel.param_axes`), and, for templates whose cells differ, the distinct
  expression shapes with an example cell. `python -m op_system.validate`
  applies it to bare specs or flepimop2 configurations (#205).
- Routing transitions: a transition that binds one axis under an alias in
  `from` (`X[vax=u, imm:i]`) and another in `to` (`X[vax=v, imm:j]`) moves
  mass along that axis with a matrix-valued rate such as
  `nu * eta[time, imm:i, imm:j]`. It is lowered once per template to a
  contraction, so one transition replaces one coordinate-pinned transition
  per matrix entry and compiles in milliseconds at hundreds of coordinates.
  Self-routing diagonals are no-ops, the routed axis cannot be a block axis,
  and routing transitions have no `reactions` artifact yet. `validate_spec`
  counts them under `routing_transitions` (#88, step 2).
- `flepimop2-op_system` provides a `sparse_table` parameter module. It builds
  a routing matrix such as `eta[time, imm, imm]` from a declared support
  whose entries are numbers or nested parameter configurations (for example
  one per-day CSV series per `(imm_from, imm_to)` pair), and it exposes the
  support positions for inference. A full matrix remains a `fixed` parameter
  with a shape. On the COVID loc3 production spec, one routing transition
  plus a `sparse_table` reproduces the 17 coordinate-pinned vaccination
  transitions to 1e-17 (#88, step 3).

### Changed

- `flepimop2-op_system` now types flat stepper state and results with
  Flepimop2's backend-neutral `Array` protocol, matching its existing
  namespace-preserving NumPy and JAX behavior (#229).
- Normalization no longer expands every cell's reductions or renders every
  cell's equation string eagerly. `NormalizedRhs.equations`,
  `equations_ir`, and `equations_ir_reduce` may be lazy sequences, built
  on first access, that index, iterate, compare, hash, and pickle like
  tuples; their annotations are now `Sequence`. The first cell of each
  distinct equation is still expanded during normalization, so template
  errors surface as before. Block-axis stripping is lazy, and compile skips
  the history-operator scan when the spec calls no history helpers
  (`meta["op_system_may_have_history"]`). A routing reduction over 61 immune
  coordinates now normalizes and compiles in 1.5 s instead of 15.1 s, and
  the production COVID loc3 spec in 0.8 s instead of 15.2 s, with an
  identical compiled right-hand side (#88, step 1).

### Fixed

- The flepimop2 provider now declares its actual `flepimop2>=0.3.0`
  compatibility floor, and clean-wheel release validation exercises the
  lowest published direct dependencies instead of installing flepimop2 from
  its development branch.
- Normalizing a transitions spec no longer rewrites the caller's
  `transitions` entries in place when stripping the time axis from rates,
  so normalizing the same spec twice keeps time-varying parameters
  time-varying. Time stripping also matches `axis:alias` subscripts.
- `validate_spec` no longer lists synthesized coordinate masks
  (`__op_system_mask__*`) among consumed parameters.
- `validate_spec` computes `shape_groups` only when vectorization fails.
  Comparing every cell's expanded equation took 77 s on the COVID loc3 spec
  (131 million characters); a passing spec now validates in under a second.

## [0.2.0] - 2026-08-17

### Added

- **Block-axis / PyTree state interface**: `analyze_block_axes` and
  `BlockAxisInfo` for detecting block-structured axes, `block_axes`
  forwarded to connector options, block-stripped RHS compilation, and a
  shape-polymorphic `block_pytree_eval_fn` for `vmap`-friendly
  block-structured state.
- **`OperatorDescriptor` / PyTree state interface**: `kind`/`bc` metadata,
  `factorize_axes`, `pytree_eval_fn`, and `template_shapes` for
  PyTree-native compilation.
- **History and delay operators**: `convolve_history(...)`, wired through
  `CompiledRhs.history_eval_fn` and a provider `history_stepper_fn` hook;
  `CompiledRhs.body_eval_fn` for evaluating history signal bodies once per
  outer-step boundary on adaptive/ring-buffer engines. `history(...)` and
  `delay(...)` remain reserved and still raise a targeted
  unsupported-feature error with `history_requirements=...` payloads.
- Block-structured variants of the history hooks —
  `CompiledRhs.block_history_eval_fn` / `block_body_eval_fn`, exposed by
  the provider as `block_history_stepper_fn` / `block_body_eval_fn` — for
  history/delay signals over block-axis (`vmap`-friendly) state.
- **`null` state support in `transitions` specs**, allowing transitions
  that originate from or terminate outside the tracked state.
- Shaped and time-varying parameters, including parameters that use the
  same axis twice (`apply_along` same-axis-twice support).
- Single unified `apply_along(...)` primitive, replacing `sum_over(...)`
  and `integrate_over(...)`.
- Enhanced schema validation for operator specs.
- Typed expression IR (`ExpressionString`, axis resolution, template/alias
  expansion, common-subexpression elimination) underlying the compiler —
  replaces the previous string-surgery based expansion pipeline.

### Changed

- **JAX-native, namespace-polymorphic evaluation**: compiled `eval_fn`
  now infers its array namespace from the input `y` at call time via
  `y.__array_namespace__()` instead of a compile-time backend selection.
  A single compiled callable now works with NumPy, JAX (concrete and
  traced), and other Array-API backends, and is trace-pure under
  `jax.make_jaxpr`, `jax.jit`, and `jax.vmap`.
- Large internal performance improvements to specification normalization
  and vectorization (e.g. `normalize_transitions_rhs` on a representative
  continuum spec dropped from ~25s to ~2.45s), plus a fix for an alias
  expansion out-of-memory issue.

### Deprecated

- `compile_spec(xp=..., backend=...)` and `compile_rhs(rhs, xp=...)`: the
  `xp`/`backend` kwargs are now ignored and emit a `DeprecationWarning`.
  Pass JAX arrays for a JAX-native call, or NumPy arrays for a NumPy call —
  the backend is inferred from `y` at call time. These kwargs will be
  removed in a future release.

### Fixed

- `OperatorDescriptor` now preserves normalized operator names, expanded
  `apply_to` state selections, jump directions, and symbolic or numeric
  velocity/rate coefficients instead of silently dropping them (#210).
- Several axis-handling edge cases: continuous-axis coordinate lookups,
  shaped-parameter subscript vectorization, bare axis-label binding
  variables in `apply_along` bodies, and reduced-target axis preservation
  through IR lowering.
- Excluded axis names, template bases, and builtins from parameter-name
  inference in `normalize`.

## [0.1.2] and earlier

Released before this changelog was introduced. See the
[GitHub releases](https://github.com/ACCIDDA/op_system/releases) for the
auto-generated PR history of those versions.
