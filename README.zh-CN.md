# GGUFusion

[English](README.md)

GGUFusion 是一个面向 GGUF 扩散模型的高性能后端。它的重点不是做一个 ComfyUI
fork，而是把 GGUF denoiser 的后端、kernel 热路径、放置规划和 probe 工具做成可复用的
runtime 能力。

## 项目定位

- **GGUF 原生**：直接理解 tensor layout、quant metadata 和 grouping。
- **后端优先**：CLI、ComfyUI、脚本 runner 都只是适配层。
- **单卡先成立**：当前公开面以单卡性能和工具链为主。
- **双分支策略**：
  - `stable`：公开发布面，只放成熟能力
  - `dev`：研发分支，承接双卡 TP、workflow 适配和机器相关自动化

## 当前公开能力

- GGUF 文件检查与 tensor catalog
- GGML quant contract 校验
- loaded model 的 module scan、trace 和 placement planning
- split-runtime simulation
- 单卡 `LTX/Sulphur` sampler probe
- 单卡 `Flux / Wan / Krea2` workflow runner 与 A/B 验证辅助

## 已支持模型矩阵

| 模型 | SM75 | SM86 | 单卡 denoiser | workflow 路径 | 公开对比口径 | 当前状态 |
| --- | --- | --- | --- | --- | --- | --- |
| LTX/Sulphur | 支持 | 支持 | 支持 | sampler probe / workflow | clean A/B | 稳定 |
| Flux.1 Dev | 支持 | 支持 | 支持 | workflow runner | clean A/B | 稳定 |
| Wan2.2 T2V | 支持 | 支持 | 支持 | workflow runner | clean A/B | 稳定 |
| Krea2 Turbo | 支持 | 支持 | 支持 | workflow runner | GGUFusion-only | 稳定 |

补充：

- `Krea2` 当前不再强求 baseline-backed A/B，因此公开口径以 `GGUFusion-only` 为主。
- 双卡 TP 仍属于研发能力，不在这张支持矩阵里作为默认发布能力承诺。

## 单卡性能概览

主口径优先看 `denoise inner`，因为它最接近 GGUFusion 本体负责的后端热路径。

### SM86 / RTX 3080Ti Laptop 16G

| 模型 | 任务口径 | 参考 `denoise inner` | GGUFusion `denoise inner` | 加速比 |
| --- | --- | ---: | ---: | ---: |
| LTX/Sulphur | `256x160`, `5f`, `2` steps | `7.888s` | `4.462s` | `1.77x` |
| Flux.1 Dev | `512x512`, `4` steps | `4.965s` | `2.728s` | `1.82x` |
| Wan2.2 T2V | `320x320`, `17f`, `4` steps | `6.901s` | `5.803s` | `1.19x` |
| Krea2 Turbo | `latent-only` | `GGUFusion-only` | `6.924s` | `n/a` |

### SM75 / RTX 2080 Ti 22G

| 模型 | 任务口径 | 参考 `denoise inner` | GGUFusion `denoise inner` | 加速比 |
| --- | --- | ---: | ---: | ---: |
| LTX/Sulphur | `384x224`, `17f`, `2` steps | `11.934s` | `5.478s` | `2.18x` |
| Flux.1 Dev | `512x512`, `4` steps | `3.705s` | `1.977s` | `1.87x` |
| Wan2.2 T2V | `320x320`, `17f`, `4` steps | `8.709s` | `7.089s` | `1.23x` |
| Krea2 Turbo | `latent-only` | `GGUFusion-only` | `6.171s` | `n/a` |

`Krea2` 当前主 README 里只并入 `latent-only` 主口径；`full image` 的 execution、
KSampler 和 peak VRAM 指标继续保留在
[docs/WORKFLOW_MATRIX_2026-07-04.zh-CN.md](docs/WORKFLOW_MATRIX_2026-07-04.zh-CN.md)。

## 安装

```bash
python -m pip install -e .
```

本地 probe 仍然要求你自己的环境里已经具备 `torch` 和相应模型资产。

## 快速上手

### 1. 检查 GGUF 文件

```bash
ggufusion inspect /path/to/model.gguf
ggufusion tensor-catalog /path/to/model.gguf --grouping auto
ggufusion quant-contract /path/to/model.gguf
```

### 2. 做拓扑与放置规划

```bash
ggufusion topology --simulate-devices 2 --simulate-memory-bytes 12884901888
ggufusion plan /path/to/model.gguf --simulate-devices 2
```

### 3. 对已加载模型做 module scan

```bash
PYTHONPATH=src:. ggufusion module-scan \
  --factory tests.fixtures.fake_models:make_fake_ltx_model

PYTHONPATH=src:. ggufusion module-plan \
  --factory tests.fixtures.fake_models:make_fake_ltx_model_with_forward \
  --simulate-devices 2 \
  --trace-forward
```

### 4. 运行 probe

```bash
PYTHONPATH=src:scripts:. python scripts/gguf_q4k_cuda_probe.py --help
PYTHONPATH=src:scripts:. python scripts/gguf_q4k_linear_probe.py --help
PYTHONPATH=src:scripts:. python scripts/ltx_sulphur_comfy_sampler_probe.py --help
```

在仓库根目录执行 `python -m pip install -e ".[test]"`，然后运行 `python -m pytest -q`。

## 高性能 preset

工作流 runner 需要可通过 SSH 访问的 worker，并在该机器上准备好 ComfyUI 和模型。用 `GGUFUSION_REMOTE_HOST` 或 `--remote-host` 指定 SSH 目标。如安装路径不同，可传入 `--remote-comfy-root` 和 `--remote-runtime-root`。其他配置可通过各 runner 的 `--help` 查看。

运行 Sulphur 时，可在 worker 上通过 `GGUFUSION_SM86_GPU` 和 `GGUFUSION_SM75_GPU` 指定卡号。模型检查的本地搜索目录可在执行检查的机器上通过 `GGUFUSION_LOCAL_MODEL_PATHS` 配置。


当前仓库已经固化了一个可复现的高性能 preset：
`ggufusion-core-fp16-patch0`

```bash
python scripts/run_model_workflow_ab.py \
  --family wan \
  --gpu 0 \
  --run-id wan_sm86_patch0_fastpath \
  --optimization-preset ggufusion-core-fp16-patch0 \
  --require-preset-alignment
```

这个 preset 做两件事：

1. **运行时层面**
   - `force_unet_dtype=float16`
   - optimized lane `between-prompts-memory-reset=off`
   - 自动 `mixrt` lane runtime 选择
   - sibling GPU text encode

2. **语义层面**
   - 对 `Wan` 默认把 `wan_lora_strength=0.0`
   - 也就是显式切到 `patch_count=0` 的 base-model 路线

如果你要保留 `Wan` 的 LoRA，请显式传：

```bash
--wan-lora-strength 1.0
```

如果你只想先看 preset 最终会解析成什么配置，可以先 dry-run：

```bash
python scripts/run_model_workflow_ab.py \
  --family wan \
  --gpu 0 \
  --run-id patch0_contract_probe \
  --optimization-preset ggufusion-core-fp16-patch0 \
  --dry-run
```

## 文档

- [docs/DESIGN.md](docs/DESIGN.md)：架构与范围
- [docs/BRANCHES.md](docs/BRANCHES.md)：`stable` / `dev` 分支策略
- [docs/PROJECT_STATUS.zh-CN.md](docs/PROJECT_STATUS.zh-CN.md)：当前发布面与成熟度
- [docs/WORKFLOW_MATRIX_2026-07-04.zh-CN.md](docs/WORKFLOW_MATRIX_2026-07-04.zh-CN.md)：当前模型矩阵
- [docs/LOADED_MODEL_INTROSPECTION.md](docs/LOADED_MODEL_INTROSPECTION.md)：module scan 与 split runtime

## 当前推荐

当前最推荐的公开使用路线仍然是**单卡**。双卡 TP 仍在研发中，还不是默认发布能力。

## 许可证

GGUFusion 采用 Apache License 2.0。完整条款见 [LICENSE](LICENSE)。
