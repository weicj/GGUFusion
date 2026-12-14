# GGUF File Baseline

This slice adds GGUFusion-owned file-level GGUF inspection primitives. It is
intentionally limited to model-file facts and does not implement denoise
execution.

## Surfaces

- `ggufusion inspect <model.gguf>`
- `ggufusion tensor-catalog <model.gguf>`
- `ggufusion quant-contract <model.gguf>`

## Scope

- GGUF header, metadata, tensor table, alignment, tensor data offset.
- Tensor physical/logical/planned bytes.
- GGML type names and layout contracts for common GGUF scalar and K-quant types.
- Basic `blk.N.` grouping for LLM-style fixtures, with `none` grouping available
  for non-LLM files until diffusion adapters add their own grouping rules.

## Non-Scope

- ComfyUI loaded model introspection.
- LTX/Sulphur or Wan adapter logic.
- Multi-GPU placement.
- Denoise runtime.
- NexaLLM runtime/session/server dependencies.

## Relationship To NexaLLM

The design borrows proven concepts from NexaLLM's GGUF reader, quant contract,
tensor catalog, and verification style, but GGUFusion keeps its own package and
does not depend on NexaLLM's roadmap or LLM runtime.

