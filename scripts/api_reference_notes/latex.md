## Equation export record fields

These immutable tuples contain strings, other immutable records and tuples; they
retain no solver state arrays or fitted parameter buffers. Names refer to the
compiled expanded layout. The export records expressions and annotations, not
numerical solutions, uncertainty estimates or dimensional verification.

### LatexEquation

| Field | Meaning and contract |
| --- | --- |
| `name` | Compiled name of the state, alias or observable described by this equation. |
| `kind` | Entry category: state, alias or observable. |
| `left` | LaTeX left-hand fragment: a time derivative for a state, or its bound symbol for an alias or observable. |
| `right` | LaTeX expression after the requested coordinate substitution and any explicit compiled gauge anchors. No algebraic simplification is performed. |

### LatexSymbol

| Field | Meaning and contract |
| --- | --- |
| `name` | Compiled binding name. Added log coordinates use an internal name; retain their definitions to interpret them. |
| `symbol` | LaTeX math fragment used in the equations. Caller overrides are trusted commands, not sanitized text. |
| `kind` | Binding category, including state, alias, parameter, observable, time or an added coordinate. |
| `units` | Declared annotation, or None when absent. No conversion or dimensional checking is performed. |
| `description` | Optional literal annotation; the assembled fragment escapes annotation text. |
| `scale` | Declared state scale when available, or None. This annotation alone does not request transformed equations. |

### LatexExport

| Field | Meaning and contract |
| --- | --- |
| `model` | StructuralModelIdentity of the compiled source. It does not separately identify the requested rendered coordinate view. |
| `equations` | Ordered tuple of LatexEquation records for the bounded supported model. Unsupported contributions raise rather than being silently omitted. |
| `symbols` | Ordered tuple of LatexSymbol records, including added coordinate bindings when requested. |
| `gauge_actions` | LaTeX fragments for the original declared positive scalings; these are not residual symmetries of anchored equations or an identifiability certificate. |
| `latex` | Assembled LaTeX fragment requiring amsmath, including equations, declarations and symbol table. It is not a standalone document. |
| `coordinate_system` | Natural by default, or declared when explicitly requested. The actual string values are "natural" and "declared". |
| `coordinate_definitions` | Tuple of declared positive-state log definitions, empty for the natural view. These state the domain without certifying trajectory positivity. |
| `gauge_anchors` | Tuple of explicit anchors already bound by compilation, empty when absent; no anchor is selected by the renderer. |

See the [executed equation export guide](../guides/latex-export.md) for natural
and declared-coordinate examples and the full refusal contract. Retain the whole
artifact when recording which coordinate and anchor view was rendered.
