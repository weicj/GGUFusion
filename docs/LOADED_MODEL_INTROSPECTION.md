# Loaded Model Introspection

This slice adds a task-neutral loaded-model scan surface. It prepares the path
from GGUF file facts to real denoiser block placement.

## Commands

- `ggufusion module-scan --factory MODULE:CALLABLE`
- `ggufusion module-plan --factory MODULE:CALLABLE --simulate-devices 2`
- `ggufusion trace-forward --factory MODULE:CALLABLE --forward-method forward`
- `ggufusion run-forward-split --factory MODULE:CALLABLE --simulate-devices 2`

The factory must return a loaded model object. If the object exposes PyTorch-like
`named_modules()`, `parameters(recurse=...)`, and `children()` methods, GGUFusion
can scan it without depending on a specific framework at import time.

## Current Block Detection

Default block patterns:

- `transformer_blocks.N`
- `double_blocks.N`
- `single_blocks.N`
- `blocks.N`
- `blk.N`

Custom regexes can be passed with repeated `--block-pattern` arguments. Each
regex must include one capture group for the block index.

## Why This Matters

Milestone 1 needs a continuous denoise job split by denoiser blocks. GGUF file
tensor grouping is not enough; GGUFusion must observe the loaded PyTorch/ComfyUI
module tree and produce a block artifact before runtime placement can be safe.

## Next Real-Environment Adapter

The next slice should add an LTX/Sulphur factory in the target ComfyUI
environment that:

1. Loads the existing Sulphur/LTX GGUF denoiser.
2. Applies or reports LoRA state.
3. Returns the loaded denoiser object to `module-scan`.
4. Exposes a zero-argument forward wrapper that runs one tiny denoise step.

Until that real factory exists, `module-plan` and `run-forward-split` only prove
the artifact chain and placement mechanics, not actual denoise execution or
speedup.

## Activation Trace

`trace-forward` registers forward hooks on detected blocks and records:

- block name and index
- elapsed wall time for the block call
- input tensor-like shape/dtype/device/bytes
- output tensor-like shape/dtype/device/bytes

For real LTX/Sulphur work, this should be run on one tiny denoise step first.
The resulting activation bytes are the missing input for estimating the
cross-device boundary cost in the placement plan.

## Forward Split

`run-forward-split` is the current bridge from introspection to execution. It
loads the factory, scans the model, plans blocks, moves scanned block modules to
planned devices, installs pre-hooks, then calls the factory-provided forward
method. This is closer to the real denoiser path than manually iterating blocks,
because embeddings, conditioning, residual wiring, and output handling remain
inside the model's own forward implementation.

The target LTX/Sulphur factory should therefore make `forward()` run a minimal
single denoise step and return the latent/model output. GGUFusion will handle
block-level device movement and emit the runtime event JSON.
