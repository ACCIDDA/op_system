# Changelog

Current and future changes to `flepimop2-op-system` are recorded here. Core
`op-system` releases have an independent lifecycle and do not publish this
provider.

## [Unreleased]

## [0.13.0] - 2026-12-11

- Prepare the matching `op-system==0.13.0` dependency; this pair is not yet
  published. Publish the core first after a separate maintainer decision.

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
