# GGUFusion Design

## Positioning

GGUFusion is a high-performance engine/backend layer for GGUF diffusion
models. Its released surface is smaller than the long-term vision: the public
branch centers on single-card backend/kernel surfaces and validation probes,
while the development branch continues to explore multi-GPU single-task
execution.

The engine should not depend on ComfyUI as its core runtime. ComfyUI is an
integration target that supplies workflow ergonomics and post-processing.

## Architecture

```text
Core Engine
  - GGUF model loading/introspection
  - model block and tensor metadata
  - device topology and memory planning
  - placement strategies
  - execution strategies
  - profiling and trace capture

Model Adapters
  - LTX/Sulphur
  - Wan
  - future video/image diffusion GGUF families

Integrations
  - CLI
  - Python API
  - ComfyUI nodes
  - HTTP service
```

## Stable Branch Milestone

Ship a clean public branch that exposes:

- GGUF-native inspect/catalog/quant tooling
- loaded-model scan, trace, plan, and split-runtime simulation
- single-card Sulphur/LTX backend probes
- a clear branch policy that keeps unfinished dual-GPU claims out of the public default

## Development Branch Milestone

Run one continuous LTX/Sulphur GGUF denoise job across a two-GPU setup using
model-internal tensor/operator parallelism with real latency and capacity wins
over single-card execution.

Success criteria:

- No temporal segment concat.
- One continuous video latent output.
- Lower per-GPU peak VRAM than single-GPU execution.
- Output can be decoded by the existing ComfyUI VAE/save path.
- Benchmark against representative single-card denoise and full-workflow baselines.

## Non-Goals For The Current Public Branch

- General support for every GGUF model family.
- Publicly claiming full tensor parallelism inside every attention/FFN layer.
- Replacing ComfyUI's UI/workflow system.
- Matching xDiT's full feature set.

## Open Technical Questions

- How much of `ComfyUI-GGUF` model structure is introspectable without forking it?
- Can block-level device placement be controlled with existing PyTorch module boundaries?
- How does LoRA application interact with block placement for GGUF denoisers?
- What activation payload crosses GPU boundaries for LTX/Sulphur at 1024x576/121f?
- Does inter-GPU transfer overhead make block split useful for latency, or only capacity?
