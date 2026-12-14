# GGUFusion

[简体中文](README.zh-CN.md)

GGUFusion is a high-performance backend for GGUF diffusion models. The project
is not framed as a ComfyUI fork. Its focus is the reusable runtime layer:
backend execution, denoiser hot paths, kernel-oriented optimization, placement
planning, and probe tooling.

## Project Shape

- **GGUF-native**: understands tensor layout, quant metadata, and grouping
  directly from GGUF files.
- **Backend-first**: CLI, ComfyUI adapters, and workflow runners are surfaces
  built around the runtime.
- **Single-card first**: the current public release surface is centered on
  single-card performance and tooling.
- **Two-branch discipline**:
  - `stable`: public release surface
  - `dev`: active research branch for dual-GPU TP, workflow adaptation, and
    machine-specific automation

## Current Public Surface

- GGUF inspection and tensor catalog tooling
- GGML quant contract validation
- loaded-model module scan, trace, and placement planning
- split-runtime simulation
- single-card `LTX/Sulphur` sampler probe
- single-card workflow automation and A/B helpers for `Flux / Wan / Krea2`

## Supported Model Matrix

| Model | SM75 | SM86 | Single-card denoiser | Workflow path | Public comparison lane | Current status |
| --- | --- | --- | --- | --- | --- | --- |
| LTX/Sulphur | Supported | Supported | Supported | sampler probe / workflow | clean A/B | Stable |
| Flux.1 Dev | Supported | Supported | Supported | workflow runner | clean A/B | Stable |
| Wan2.2 T2V | Supported | Supported | Supported | workflow runner | clean A/B | Stable |
| Krea2 Turbo | Supported | Supported | Supported | workflow runner | GGUFusion-only | Stable |

Notes:

- `Krea2` is no longer forced into a baseline-backed A/B shape when the
  baseline route itself is not reliable. Its public release shape is
  `GGUFusion-only`.
- Dual-GPU tensor parallel is still a development-track capability and is not
  claimed in this public support matrix as a default release feature.

## Single-Card Performance Snapshot

The primary metric is `denoise inner`, because it is the closest maintained
scope to GGUFusion's own backend hot path.

### SM86 / RTX 3080Ti Laptop 16G

| Model | Workload | Reference `denoise inner` | GGUFusion `denoise inner` | Speedup |
| --- | --- | ---: | ---: | ---: |
| LTX/Sulphur | `256x160`, `5f`, `2` steps | `7.888s` | `4.462s` | `1.77x` |
| Flux.1 Dev | `512x512`, `4` steps | `4.965s` | `2.728s` | `1.82x` |
| Wan2.2 T2V | `320x320`, `17f`, `4` steps | `6.901s` | `5.803s` | `1.19x` |
| Krea2 Turbo | `latent-only` | `GGUFusion-only` | `6.924s` | `n/a` |

### SM75 / RTX 2080 Ti 22G

| Model | Workload | Reference `denoise inner` | GGUFusion `denoise inner` | Speedup |
| --- | --- | ---: | ---: | ---: |
| LTX/Sulphur | `384x224`, `17f`, `2` steps | `11.934s` | `5.478s` | `2.18x` |
| Flux.1 Dev | `512x512`, `4` steps | `3.705s` | `1.977s` | `1.87x` |
| Wan2.2 T2V | `320x320`, `17f`, `4` steps | `8.709s` | `7.089s` | `1.23x` |
| Krea2 Turbo | `latent-only` | `GGUFusion-only` | `6.171s` | `n/a` |

In the main README, `Krea2` is merged into the top-level performance tables
using its `latent-only` denoiser metric. The fuller `full image` execution,
KSampler, and peak-VRAM numbers remain in
[docs/WORKFLOW_MATRIX_2026-07-04.zh-CN.md](docs/WORKFLOW_MATRIX_2026-07-04.zh-CN.md).

## Installation

```bash
python -m pip install -e .
```

Local probes still assume that your environment already provides `torch` and
the relevant model assets.

## Quick Start

### 1. Inspect a GGUF file

```bash
ggufusion inspect /path/to/model.gguf
ggufusion tensor-catalog /path/to/model.gguf --grouping auto
ggufusion quant-contract /path/to/model.gguf
```

### 2. Run topology and placement planning

```bash
ggufusion topology --simulate-devices 2 --simulate-memory-bytes 12884901888
ggufusion plan /path/to/model.gguf --simulate-devices 2
```

### 3. Scan a loaded model object

```bash
PYTHONPATH=src:. ggufusion module-scan \
  --factory tests.fixtures.fake_models:make_fake_ltx_model

PYTHONPATH=src:. ggufusion module-plan \
  --factory tests.fixtures.fake_models:make_fake_ltx_model_with_forward \
  --simulate-devices 2 \
  --trace-forward
```

### 4. Run the probes

```bash
PYTHONPATH=src:scripts:. python scripts/gguf_q4k_cuda_probe.py --help
PYTHONPATH=src:scripts:. python scripts/gguf_q4k_linear_probe.py --help
PYTHONPATH=src:scripts:. python scripts/ltx_sulphur_comfy_sampler_probe.py --help
```

From the repository root, run `python -m pip install -e ".[test]"` followed by `python -m pytest -q`.

## High-Performance Preset

The workflow runners need an SSH-accessible worker with ComfyUI and the relevant model assets. Set `GGUFUSION_REMOTE_HOST` to your SSH destination or pass `--remote-host`. Use `--remote-comfy-root` and `--remote-runtime-root` if your installation uses different paths. See each runner’s `--help` for options.

For the Sulphur runner, configure worker GPU indices with `GGUFUSION_SM86_GPU` and `GGUFUSION_SM75_GPU` on the worker. Set `GGUFUSION_LOCAL_MODEL_PATHS` on the machine where you run the asset check to override the local model search path.


The repository currently hardens one reproducible fast-path preset:
`ggufusion-core-fp16-patch0`

```bash
python scripts/run_model_workflow_ab.py \
  --family wan \
  --gpu 0 \
  --run-id wan_sm86_patch0_fastpath \
  --optimization-preset ggufusion-core-fp16-patch0 \
  --require-preset-alignment
```

This preset has two layers:

1. **Runtime policy**
   - `force_unet_dtype=float16`
   - optimized-lane `between-prompts-memory-reset=off`
   - automatic `mixrt` lane runtime selection
   - sibling-GPU text encode when available

2. **Semantic policy**
   - for `Wan`, it also sets `wan_lora_strength=0.0`
   - that explicitly switches the run onto the `patch_count=0` base-model lane

If you want to keep the `Wan` LoRA enabled, pass:

```bash
--wan-lora-strength 1.0
```

If you only want to inspect the resolved preset before touching the remote
machine, run a dry-run:

```bash
python scripts/run_model_workflow_ab.py \
  --family wan \
  --gpu 0 \
  --run-id patch0_contract_probe \
  --optimization-preset ggufusion-core-fp16-patch0 \
  --dry-run
```

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md): architecture and scope
- [docs/BRANCHES.md](docs/BRANCHES.md): `stable` / `dev` policy
- [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md): released surface and maturity
- [docs/WORKFLOW_MATRIX_2026-07-04.zh-CN.md](docs/WORKFLOW_MATRIX_2026-07-04.zh-CN.md): current model matrix
- [docs/LOADED_MODEL_INTROSPECTION.md](docs/LOADED_MODEL_INTROSPECTION.md): module scan and split-runtime surfaces

## Current Recommendation

The recommended public route is still **single-card execution**. Dual-GPU
tensor parallel remains an active development track, not a default release
claim.

## License

GGUFusion is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
