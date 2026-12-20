# Improving the Compute Efficiency of Puro-2B

清华大学 IIIS · LLMs from Scratch · Fall 2026 · Speedrun Track · Topic 1

## 2026-12-20 · RTX 5090 双节点生产训练

**[生产实验与成本审计报告](results/RTX5090_PRODUCTION_REPORT.md)** · [交互导览](https://puro-2b-speedrun.github.io/puro-2b-efficiency/) · [进度日志](docs/PROGRESS.md)

我们在 16 张 RTX 5090 上训练 Dense Puro-2B。第 1,451 至 3,128 步的 8.161 小时窗口内，**端到端吞吐为 22,444 tok/s/GPU**，含在线验证与保存。原始训练吞吐为 22,642，墙钟额外用时为 0.88%。未出现跳步或 NaN。

| 证据 | 结果与边界 |
|---|---|
| 论文基线 | [Puro-2B](https://arxiv.org/pdf/2608.27370v2#page=40) 两阶段共 22,514.41 GPU-h。按完整步反推 P1 为 20,310、P2 为 16,172、综合为 **17,276 tok/s/GPU**。GPU 数量和计时范围不同。 |
| 同机对照 | 在相同的 16/12 布局上，BF16 通信使吞吐提高 2.83%。生产沿用上游的 18/10 布局与 FP8，采用 FA2、单槽 BF16 通信和每段 3 层重算。 |
| 质量验证 | 第 1,450 步的导出与评测演练均分为 30.38%。CSV 使用 C-Eval 和 CMMLU，论文使用 MMLU-Pro 和 BBH。正式同口径分数待测。 |
| 预算情景 | C+ 约 860B 个训练位置。假设全程维持双节点短测速度并加 5% 用时，预计 11,078 GPU-h，节省 50.80%。其中缩短训练计划贡献 39.21 个百分点。 |

[课程目标](docs/REQUIREMENTS_AND_RUBRIC.md)为论文 15 项均分 ≥ 57.81%，同时训练成本 ≤ 15,760 RTX 5090 GPU-h。**目前尚未验证达标。** 训练仅用锁定语料 `puro-historical-v1-20261202`。

## 2026-12-09 至 12-12 · H100 中期原型归档

以下是 [Sprint 7](results/SPRINT7_REPORT.md) 阶段的代理实验与历史预算。单层 MoE 优势未在消费卡整步测试中兑现，原生 NVFP4 也未通过速度和显存门槛。下表保留当时的候选方案，当前生产采用上方的 Dense 配置。

| 方案层级 | 配置组合（逐级累加） | 预估 1.4T RTX 5090 卡时 | 相对基线节省 | 中期证据 |
|---|---|---:|---:|---|
| 官方基线 | Puro-2B Dense FP8 + 原版 P1 `PP=2`、P2 `PP=4` | `22,514 H` | `0.0%` | 论文基线（15 项均分 `57.81`） |
| **Tier 1（中期首选）** | 单核融合 `FastGroupedMoE` (`k=3`, 全注意 `4-in-1`, `3D MuonH`, `scale=2.5`, `PP=4 7\|8\|8\|5`, BF16 LM Head) + Phase-1 `RegMix` + Phase-2 `Tail-55%` + 冻结路由 Soup | **`11,343 H`** | **`-49.6%`** | H100 真 2B 两阶段代理对照（`~14–17B` tok）实测 `35.64% > 35.28%` + 跨机 `<32 GB` 已验证 |
| **Tier 2（Puro-Next）** | 在 Tier 1 基础上升级为 `Shared+k2` + `Compact GPU Engram (PP=4)` + 原创 `25%` 难词稀疏 `MTP-1`（0 推理开销） | **`~10,600 H`** | **`-52.9%`** | `0.6B` Mix 6/6 高于随机（`MC-4 +56.6% rel`）+ 跨机 `PP=4` `31.15 GB < 32 GB` + 真 2B `@2,648` 未退火 `31.26%` |
| **Tier 3（Blackwell NVFP4）** | 在 Tier 2 基础上叠加 Blackwell 原生 `Hybrid 80% NVFP4 → 20% FP8` | **`~8,600 H`** | **`-61.8%`** | H100 模拟配对差 `0.00 pp`，后续原生测试未通过 |

> 中期真 2B 对比覆盖 P1 的 10.49B 和两阶段约 14–17B 个训练位置。表中的卡时均为当时外推，历史评测沿用各实验的任务清单。

## 文档与报告

- [docs/index.html](docs/index.html) / [docs/puro_overview.html](docs/puro_overview.html) — 交互式项目架构与实验导览页（已部署至 GitHub Pages）
- [docs/PLAN.md](docs/PLAN.md) — 整体技术路线、实验协议与里程碑
- [docs/PROGRESS.md](docs/PROGRESS.md) — 生产记录和中期实验日志
- [results/SPRINT7_REPORT.md](results/SPRINT7_REPORT.md) — Sprint #7 跨机 5090、25% 稀疏 MTP、融合 Triton AttnRes v2.1 与全注意真 2B 报告
- [docs/REQUIREMENTS_AND_RUBRIC.md](docs/REQUIREMENTS_AND_RUBRIC.md) — Topic 1 任务要求与约束
- [docs/OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md) — 待确认问题记录

## 目录结构

```text
docs/       项目计划、进度日志与 GitHub Pages 交互式导览页
fast_moe/   单核融合 FastGroupedMoE、3D MuonH、Engram、25% 难词稀疏 MTP、融合 Triton AttnRes、NVFP4 仿真
patches/    面向 Puro-Megatron 的完整纯净补丁（fast_moe_puro_megatron.patch）
scripts/    集群训练、15-Benchmark 评测、跨机 5090 预检与画图脚本
results/    全部阶段报告、Official Puro-15 JSON、跨机系统汇总与配图（不含 checkpoint）
```

## 上游仓库与数据集

- 训练代码：[thu-pacman/Puro-Megatron](https://github.com/thu-pacman/Puro-Megatron)（基于 Megatron-LM `core_v0.16.0`）
- 数据：[thu-pacman/Puro-2B](https://huggingface.co/datasets/thu-pacman/Puro-2B)
- 模型：[thu-pacman/Puro-2B-Base](https://huggingface.co/thu-pacman/Puro-2B-Base)
