# GGUFusion 当前模型矩阵（SM75 / SM86，2026-07-04）

这份报告只保留当前还能被现有 artifact 直接证明的结果。

口径约定：

- `Flux` / `Wan`：使用当前远端状态下的 clean A/B。
- `Krea2`：不再强求 `ComfyUI` baseline。如果 baseline 本身起不来，就只统计 `GGUFusion` 自己的可运行结果。
- 主关注指标：
  - `elapsed_sec`
  - `execution_sec`
  - `cfg_guider_inner_sample_last`
  - `KSampler` / `KSamplerAdvanced last_wall_ms`
  - `peak VRAM`

## Sulphur / Flux / Wan clean A/B

| GPU | 模型 | 任务口径 | 路线 | elapsed | execution | denoise inner | sampler wall | peak VRAM |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| SM75 / 2080 Ti 22G | LTX/Sulphur | `384x224`, `17f`, `2` steps | original | `58.198s` | `56.287s` | `11.934s` | `34.962s` | `15709 MiB` |
| SM75 / 2080 Ti 22G | LTX/Sulphur | `384x224`, `17f`, `2` steps | GGUFusion | `52.074s` | `49.808s` | `5.478s` | `28.430s` | `15651 MiB` |
| SM75 / 2080 Ti 22G | Flux.1 Dev | `512x512`, `4` steps | original | `23.028s` | `22.432s` | `3.705s` | `13.151s` | `12245 MiB` |
| SM75 / 2080 Ti 22G | Flux.1 Dev | `512x512`, `4` steps | GGUFusion | `22.026s` | `21.041s` | `1.977s` | `11.691s` | `14283 MiB` |
| SM75 / 2080 Ti 22G | Wan2.2 T2V | `320x320`, `17f`, `4` steps | original | `68.112s` | `67.116s` | `8.709s` | `32.632s` | `16063 MiB` |
| SM75 / 2080 Ti 22G | Wan2.2 T2V | `320x320`, `17f`, `4` steps | GGUFusion | `53.296s` | `52.144s` | `7.089s` | `19.963s` | `20981 MiB` |
| SM86 / 3080Ti Laptop 16G | LTX/Sulphur | `256x160`, `5f`, `2` steps | original | `42.182s` | `40.720s` | `7.888s` | `19.563s` | `15708 MiB` |
| SM86 / 3080Ti Laptop 16G | LTX/Sulphur | `256x160`, `5f`, `2` steps | GGUFusion | `39.150s` | `37.092s` | `4.462s` | `16.181s` | `15724 MiB` |
| SM86 / 3080Ti Laptop 16G | Flux.1 Dev | `512x512`, `4` steps | original | `20.032s` | `19.677s` | `4.965s` | `11.233s` | `12018 MiB` |
| SM86 / 3080Ti Laptop 16G | Flux.1 Dev | `512x512`, `4` steps | GGUFusion | `20.065s` | `19.412s` | `2.728s` | `10.689s` | `11836 MiB` |
| SM86 / 3080Ti Laptop 16G | Wan2.2 T2V | `320x320`, `17f`, `4` steps | original | `45.055s` | `44.754s` | `6.901s` | `18.282s` | `14832 MiB` |
| SM86 / 3080Ti Laptop 16G | Wan2.2 T2V | `320x320`, `17f`, `4` steps | GGUFusion | `44.069s` | `43.184s` | `5.803s` | `17.391s` | `14812 MiB` |

### 当前可直接复述的 A/B 结论

- `Sulphur / SM75`：
  - `denoise inner` 约 `2.18x`
  - `SamplerCustomAdvanced` 约 `1.23x`
  - `execution` 约 `1.13x`
  - `peak VRAM` 小幅下降约 `58 MiB`
- `Flux / SM75`：
  - `denoise inner` 约 `1.87x`
  - `execution` 约 `1.07x`
  - `peak VRAM` 上升约 `2.0 GiB`
- `Wan / SM75`：
  - `denoise inner` 约 `1.23x`
  - `KSamplerAdvanced` 约 `1.64x`
  - `execution` 约 `1.29x`
  - `peak VRAM` 上升约 `4.8 GiB`
- `Sulphur / SM86`：
  - `denoise inner` 约 `1.77x`
  - `SamplerCustomAdvanced` 约 `1.21x`
  - `execution` 约 `1.10x`
  - `peak VRAM` 基本持平
- `Flux / SM86`：
  - `denoise inner` 约 `1.82x`
  - `execution` 只有轻微改善，约 `1.01x`
  - `peak VRAM` 小幅下降
- `Wan / SM86`：
  - `denoise inner` 约 `1.19x`
  - `execution` 约 `1.04x`
  - `peak VRAM` 基本持平

## Krea2（GGUFusion-only）

`Krea2` 当前不再被“必须有可启动 baseline”这个前提约束。这里分成两个口径：

- `latent-only / denoiser`
- `full image workflow`

### Denoiser / latent-only

| GPU | 路线 | elapsed | execution | denoise inner | KSampler wall | peak VRAM | 说明 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| SM75 / 2080 Ti 22G | GGUFusion | `26.036s` | `25.090s` | `6.171s` | `18.119s` | `18677 MiB` | 单卡同驻留 |
| SM86 / 3080Ti Laptop 16G | GGUFusion | `19.049s` | `18.117s` | `6.924s` | `13.241s` | `6912 MiB` | 单卡同驻留 |

### Full image workflow

| GPU | 路线 | elapsed | execution | denoise inner | KSampler wall | peak VRAM | 说明 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| SM75 / 2080 Ti 22G | GGUFusion | `26.047s` | `25.257s` | `5.937s` | `18.145s` | `6859 MiB` 主卡 + `447 MiB` 副卡 | `VAE` 放 sibling GPU，且关闭 dynamic VRAM |
| SM86 / 3080Ti Laptop 16G | GGUFusion | `18.043s` | `17.117s` | `6.777s` | `12.508s` | `6912 MiB` | 单卡 full workflow 直接闭环 |

### Krea2 当前结论

- `Krea2` 已经不是“起不来”的 blocker，`sm75/sm86` 都有真实可运行 artifact。
- `sm86` 在 `full workflow` 的总时间上明显更快：
  - `execution_sec`：`17.117s` vs `25.257s`
  - `KSampler wall`：`12.508s` vs `18.145s`
- `sm75` 如果让 `VAE` 退到 sibling GPU，并关闭 dynamic VRAM，主卡峰值显存可以从 `latent-only` 的 `18.7 GiB` 压到 `6.9 GiB` 左右。
- `Krea2` 这条线当前最值得保留的结论，不是和一个起不来的 baseline 做形式化对比，而是：
  - `GGUFusion` 已经能独立支撑 `sm75/sm86` 的 Krea2 denoiser 与 full image workflow；
  - `sm75` 的关键工程点是显存布局；
  - `sm86` 的关键价值是更低的 walltime。

## Sulphur clean A/B 修复说明

这轮 Sulphur 的 clean A/B 能重新闭环，关键不是改了 GGUF 核心 backend，而是修了 runner 的“中立 sibling 布局能力”：

- original lane 现在也允许看到 sibling GPU，用来承载 `text encoder` 与 `VAE`；
- 但 original lane 仍然保持 timing-only，不打开 `gguf_cast/q4k/dequant_cache` 这些 GGUF 核心 backend hook；
- optimized lane 才继续打开 `unet dtype override + gguf cast fastpath + q4k cuda dequant + dequant cache`。

这意味着当前 Sulphur 的对比口径更干净：

- 双方共享相同的 `text/VAE` 驻留布局，避免“baseline 只是因为 runner 看不到第二张卡而 OOM”；
- 双方真正的差异，重新回到 GGUFusion backend 本身。
