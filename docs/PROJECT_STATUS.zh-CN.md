# 项目状态

这个文档描述的是 GGUFusion 在 `stable` 分支里对外公开时的状态。

## 当前公开范围

当前公开分支聚焦在以下几类能力：

- GGUF 文件检查与 tensor catalog 生成
- GGML quantization contract 校验
- loaded model 的 module scan 与 activation trace
- 初步 placement planning 与 split runtime 仿真
- 单卡 `Sulphur/LTX` 后端 probe 与底层 GGUF kernel probe
- 可配置的单卡 ComfyUI 工作流 runner，涵盖 Sulphur/LTX、Flux、Wan 和 Krea2。已验证配置与对比口径见[性能矩阵](WORKFLOW_MATRIX_2026-07-04.zh-CN.md)。

## 已经成立的价值

即使现在还没有把双卡 TP 做到可以公开默认发布，GGUFusion 也已经有独立价值：

- **GGUF 原生工具面已经可用**：不是把 GGUF 当成黑盒。
- **后端定位是成立的**：项目不是 UI 层的小修补，而是偏 kernel/back-end 的运行时工具面。
- **单卡能力已经有项目意义**：公开分支可以围绕单卡 GGUF denoiser/backend 优化来组织。
- **发布边界清楚**：公开分支不夸大双卡现状，研发分支继续推进实验。

## 仍然处于实验阶段的内容

以下内容仍然保留在 `dev`，不作为 `stable` 的正式承诺：

- 双卡单任务 TP 的公开发布结论
- attention head / sequence parallel 的正式对外能力声明
- 强依赖特定机器的远端 runner

## 当前推荐的实际路线

截至现在，最推荐的实际使用路线仍然是**单卡**。

这并不意味着双卡路线没有价值，而是当前证据已经足够说明：

- 单卡后端工作已经能构成公开分支的核心价值；
- 双卡 TP 仍然是真实研发方向，但还不应该被包装成默认可用能力；
- 对外发布的 `stable` 分支必须把这个边界说清楚。
