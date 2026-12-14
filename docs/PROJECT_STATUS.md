# Project Status

This document describes the public status of GGUFusion as represented by the
`stable` branch.

## Released Scope

The released branch currently focuses on:

- GGUF file inspection and tensor catalog generation
- GGML quantization contract checks
- loaded-model module scan and activation tracing
- first-pass placement planning and split-runtime simulation
- single-card Sulphur/LTX backend probes and low-level GGUF kernel probes
- configurable single-card ComfyUI workflow runners for Sulphur/LTX, Flux, Wan,
  and Krea2. See the [benchmark matrix](WORKFLOW_MATRIX_2026-07-04.zh-CN.md)
  for tested configurations and comparison scope.

## What Is Already Useful

Even without released multi-GPU tensor parallel, the project already provides:

- GGUF-native introspection surfaces that are useful on their own
- a backend-first, kernel-oriented runtime model instead of a ComfyUI-only framing
- single-card GGUF denoiser/backend probe surfaces for LTX/Sulphur
- a clear separation between public release scope and ongoing research

## What Stays Experimental

The following are still development-branch work:

- dual-GPU single-task tensor parallel as a public promise
- released attention head / sequence parallel claims
- host-specific remote runners

## Operational Recommendation

Today the recommended practical path is still single-card execution.

That is not a concession. It reflects the current evidence:

- single-card backend work already has value and repeatable tooling
- dual-GPU tensor-parallel work is real research, but not yet mature enough for
  public default use
- the public branch should stay honest about that boundary
