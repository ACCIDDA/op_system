# Changelog

Current and future changes to `flepimop2-op-system` are recorded here. Core
`op-system` releases have an independent lifecycle and do not publish this
provider.

## [Unreleased]

- `axes` in the spec is optional for axes that the flepimop2 configuration declares. The
  provider adds the axes that the spec uses without declaring them. Such a system compiles
  in `model_state` or `requested_parameters`, so an error in its spec is reported there.
  Specs that declare all their axes compile at construction as before (#445).

- Compare the axes of the specification with the `axes` of the flepimop2 configuration in
  `requested_parameters`, for every axis of a parameter. Different sizes, labels or orders
  of labels are an error. Different coordinates of a continuous axis give a
  `FutureWarning`, and **will be an error in a later release**: a parameter that depends on
  the coordinate was evaluated at the points of the configuration, and used for the cells
  of the specification (#444).

## [0.14.0] - 2027-01-01

- Require the matching `op-system==0.14.0` core release. It changes the results of some
  models that were computed wrongly, and refuses others; see its
  [changelog](https://github.com/ACCIDDA/op_system/blob/main/CHANGELOG.md). The provider
  itself has not changed. Publish this provider separately after the core.

## [0.13.0] - 2026-12-31

- Require the matching `op-system==0.13.0` core release. Publish this provider
  separately after the core.

- Type history-evaluation providers with the public core `HistoryProvider` protocol.

- Add explicit `sparse_table.edge_axis` buffers and `routing_declaration()` for
  core static supports, including nested time-varying values. Parameter-only
  edge axes do not enlarge provider state shapes. Dense mode is unchanged.

## [0.12.0] - 2026-12-09

- Require the matching `op-system==0.12.0` core. Publish separately after
  the core, retaining the existing provider integration contract.

## [0.11.0] - 2026-12-08

- Require the matching `op-system==0.11.0` core release. Publish this provider
  separately after the core; the provider tag is `flepimop2-op_system-v0.11.0`.

- Forward immutable `impulses`, `impulse_times` and map-only parameter requests.
  Expose `impulse_rhs` for engines that explicitly validate and execute the
  schedule. Ordinary steppers reject impulse models, and structured callbacks
  are withheld, so older engines cannot silently ignore these state maps.

- Replace issue breadcrumbs in the sparse-table provider documentation with
  current supported behavior.

## [0.9.0] - 2026-10-19

This was the last shared core/provider release. Its full history remains in the
[repository changelog](../CHANGELOG.md#090---2026-10-19).
