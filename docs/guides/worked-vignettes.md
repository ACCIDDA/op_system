# Worked vignettes

These on-site walkthroughs begin with a declared model and explain the
resulting equations, diagrams or numerical controls. Each full page includes
the inputs, interpreted outputs, scope and reproduction commands.

| Question | Worked page | What to inspect |
| --- | --- | --- |
| Do equations and diagrams describe the same declared flow? | [One model, several representations](model-representations.md) | Physical transfer, generated equations, coordinate declarations and exported artifacts |
| What does explicit sparse routing mean? | [Static routing support](static-sparse-routing.md) | Edge order, generator entries, independent RHS checks and conserved trajectories |
| Which declared transitions can be drawn? | [Compartment-flow diagrams](transition-diagrams.md) | Chains, routing, signed shifts, absorbing losses and refused ambiguity |
| How do equations depend on state coordinates? | [Equation export](latex-export.md) | Declared transformed coordinates and gauge anchors, with bounded exporter scope |
| How does a provider consume the compiler? | [Provider campaign](provider-campaign.md) | Named axes, registration and released versus newer framework contracts |

Start with the representation walkthrough to inspect a small transfer model.
Then use the routing vignette to follow ordered edge buffers into an
independently checked dynamical system. Its figure explains a representation
contract: fewer stored coefficients do not establish faster execution.

The [capability map](capabilities.md) connects these examples to the supported
specification and compiler interfaces. Model identity, successful compilation
and an attractive diagram do not establish scientific adequacy or numerical
solver accuracy. Numerical consumers retain those responsibilities.
