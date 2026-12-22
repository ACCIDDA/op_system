# Expression selectors and reduction bindings

## Stable sums in log coordinates

Compiled expressions accept `np.logaddexp(a, b)`, which evaluates
`log(exp(a) + exp(b))` through the input array's native namespace. This avoids
forming the two exponentials directly when they could overflow. For example,
`np.exp(-np.logaddexp(0.0, -x))` expresses a logistic response in log
coordinates. Native backend precision and extreme-tail underflow still apply.
The compiler does not replace this operation with an unstable algebraic
expansion. Bounded Numba lowering, structural gauge analysis and LaTeX export
retain their separate supported-operation checks; this addition does not
extend those capabilities.

## Selectors and bindings

Within an expression, `X[loc, age:ap]` keeps the current `loc` selection while
binding the age position to the reduction variable `ap`. For example:

```text
total[loc] = apply_along(X[loc, age:ap], age=ap, kernel=sum)
```

`loc` comes from the alias's left-hand side; `ap` visits the declared age
coordinates. Nested reductions can bind additional axes without dropping the
unreduced group selector. The resulting total stays local to each group, so a
group block evaluator can retain its independence.

Use `axis:variable` inside expression brackets and `axis=variable` in the
reducer's keyword arguments. Historical examples that put `axis=variable`
inside a state subscript are not valid expression syntax in the typed-IR
compiler. Rewrite them using colon selectors and an expression-first reducer
call as above. Invalid alias expressions fail with the alias's context instead
of becoming partially expanded state names.

Initial-state parameter names and expanded transition labels retain a separate
compatibility string-substitution path. When that path binds a wildcard in a
mixed selector, it preserves all explicitly bound entries; it must not collapse
the whole selector into a cell name containing only the wildcard axis. This
compatibility behavior does not make equals selectors valid expression syntax.
