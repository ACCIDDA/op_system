# Compartment-flow diagrams

`export_transition_diagram(normalize_rhs(spec))` produces structured state/edge
records and a deterministic Graphviz DOT document. It shows the complete set of supported expanded ordinary
transitions, including unnamed transitions and source-only external inputs. Axis cells remain expanded, using their normalized state names, and
chain-generated stages appear as a linear sequence of flows.

```python
from pathlib import Path
from op_system import export_transition_diagram, normalize_rhs

rhs = normalize_rhs({
    "kind": "transitions",
    "state": ["S", "I", "R"],
    "transitions": [
        {"from": "S", "to": "I", "rate": "beta * I", "name": "infection"},
        {"from": "I", "to": "R", "rate": "gamma", "name": "recovery"},
    ],
})
graph = export_transition_diagram(rhs)
Path("sir.dot").write_text(graph.dot)
assert [(edge.source, edge.target) for edge in graph.transitions] == [
    ("S", "I"),
    ("I", "R"),
]
```

Rendering is optional and requires an external Graphviz installation:

```sh
dot -Tsvg sir.dot -o sir.svg
```

Ordinary edge labels are **per-capita hazards**, not total flows: the compiler
multiplies each by its source population. Source-only transitions have no donor
population and are labelled **absolute flux**. Rate strings retain their
normalized symbolic expressions, including references to aliases and shaped or
time-varying inputs. The graph does not expand every alias definition or show
rate-dependency edges. It does not imply mass-action stochastic kinetics,
nonnegative solutions, conservation, a numerical trajectory or a proof.

`structure_digest` hashes only the returned state and edge records. It does not
identify the complete scientific model, bound parameter values or a numerical
execution. Node IDs are generated independently of literal escaped labels. User
text is never interpolated as a DOT attribute name or node identifier.

Default bounds are 1,000 expanded states and 5,000 transitions. Supply explicit
positive integer bounds for a larger graph. This API takes an already normalized
RHS; normalization and its own expansion costs occur before diagram export.
Compact routing and axis-wide coordinate-shift metadata are explicitly refused
until a separate diagram expansion contract is supplied. Pinned coordinate
shifts that normalize to ordinary scalar edges remain supported.
Expression-only equations, additional operators, history, static impulses and
reserved dynamical blocks are refused because their complete contribution is
not represented by this initial flow-graph contract. Template collapse,
interactive diagrams remain future extensions.

Tests assert independently expected SIR, external-input, chain and axis-cell
flows. When Graphviz is installed, its independent parser also checks that
escaped labels cannot introduce extra nodes or edges. The renderer adds no
Graphviz runtime dependency and does not change normalization or compilation.


## Command line

Export one raw RHS mapping (the same object passed to `normalize_rhs`):

```shell
op-system diagram model.json -o model.dot
python -m op_system diagram model.json > model.dot
```

JSON input needs only the core package. For `.yaml` or `.yml` inputs, install
`op-system[diagram]`; YAML uses `safe_load` and cannot construct Python objects.
The input is the raw RHS mapping, not a provider configuration containing an
`rhs` field. The input extension selects the parser. Standard output contains
only DOT; input/validation/I/O errors go to standard error with a nonzero status.

`-o` creates a new file and refuses an existing path, including the input path.
Normalization and complete diagram validation precede opening the output.
`--max-states` and `--max-transitions` apply the exporter's graph-size bounds;
they do not bound YAML/JSON parsing or normalization costs. Unsupported dynamics
retain the same refusals as the Python exporter. Rendering remains a separate
Graphviz operation, for example `dot -Tsvg model.dot -o model.svg`. No external
program is invoked by the CLI.
