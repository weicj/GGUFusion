# Placement Baseline

This slice adds the first GGUFusion placement planning surface. It is a planning
artifact for future continuous denoise execution; it is not runtime execution
and does not claim speedup yet.

## Commands

- `ggufusion topology`
- `ggufusion topology --simulate-devices 2`
- `ggufusion plan <model.gguf> --simulate-devices 2`

## Current Strategy

`capacity_balanced_v1` consumes the GGUF tensor catalog and places grouped
tensors across the first two devices with a single cut. It currently estimates
resident tensor bytes only.

This is deliberately conservative because Milestone 1 needs a block/layer split
that minimizes cross-device activation transfers.

2026-05-25 placement communication update: `ggufusion.placement_plan.v1`
JSON now includes a `communication` object derived from the planned block
sequence. It records planned boundary routes, unique routes, route changes,
start/end device, and `bounce_count`. This is a planning shape check only: it
does not measure runtime transfer bytes. The promoted two-device path should
stay a single boundary with `bounce_count=0`; any planned A->B->A oscillation is
now visible before running a model.

The script-level `end-on-input` placement order now uses the shared
`swap_two_device_plan()` helper from `ggufusion.planner` instead of maintaining
its own copy. For the current two-segment split this flips the route direction
so the final segment lands back on the input/main device while preserving one
planned boundary and no route bounce.

## Next Required Runtime Work

- Add LTX/Sulphur loaded-model introspection.
- Replace generic `blk.N.` grouping with adapter-provided denoiser block groups.
- Capture real activation sizes from a denoise step.
- Fill `boundary_bytes_estimate` from activation observations.
- Execute the generated plan in one continuous denoise job.
