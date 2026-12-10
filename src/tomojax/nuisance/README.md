# tomojax.nuisance

## Purpose

`tomojax.nuisance` models per-view gain/offset drift and low-frequency
background offsets (with optional pixel masks), separating acquisition-level
drift from geometry and sample motion. (Ring/stripe correction lives in
`tomojax.corrections.Rings`, and bad-frame rejection in
`tomojax.corrections.RejectViews`.)

## Public API

- `BackgroundOffsetModel`
- `GainOffsetModel`
- `estimate_background_offset`
- `estimate_gain_offset`

## Dependencies

Allowed: `tomojax.core`, `tomojax.io`, JAX arrays.

Forbidden: private files from other modules, solvers, projectors.

## Invariants

- Nuisance state is separate from setup geometry and per-view pose.
- Public APIs must be typed.
- Provenance records must identify any nuisance correction applied.

## Tests

- `tests/test_product_surface.py` verifies the public module import surface.
- `tests/test_nuisance_models.py` verifies masked per-view gain/offset fitting,
  identity application, residual reduction for synthetic drift, and masked
  constant plus vertical-gradient background fitting.
