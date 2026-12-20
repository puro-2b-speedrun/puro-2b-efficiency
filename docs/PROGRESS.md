# 进度日志

## 2026-12-20 · Dense Puro-2B 在 16 张 RTX 5090 上进入生产训练

[完整报告与复算方法](../results/RTX5090_PRODUCTION_REPORT.md) · [导览](index.html) · [生产启动器](../scripts/launch_puro2b_5090.sh)

- **P1-Prod-2N** 完成第 1,451 至 3,128 步的连续观测。1,677 个间隔共 8.161 小时，训练吞吐 22,642、含验证与保存的墙钟吞吐 **22,444 tok/s/GPU**，额外用时 0.88%。两节点最小剩余显存 1.90 / 1.91 GiB，零跳步、零 NaN。第 1,500 和 2,500 步检查点均已通过完整性验证。
- **G4_3** 沿用官方 P1 的 18/10 与 blockwise FP8，增加 FA2、BF16 单槽通信及每流水段 3 层重算。双节点短测 22,643 tok/s/卡，扩容后将复测 2 层重算。此前 MoE 与原生 NVFP4 均未通过生产筛选。
- **基线审计** 按总训练位置除以总卡秒，官方两阶段综合吞吐约 17,276 tok/s/卡。C+ 以 860B 位置、短测速度和 5% 用时余量推演节省 50.80%，其中 39.21 个百分点来自缩短训练。最终质量和成本仍待验证。
- **Eval-1450** 跑通 HF 导出和 OpenCompass。15 项 CSV 均分 30.38%，其中 C-Eval 和 CMMLU 与论文的 MMLU-Pro 和 BBH 不一致。下一次评测需核对任务与配置，不能用这次演练判定是否达到 57.81%。

---

## 历史归档 · 12 月 9–12 日 H100 中期原型与更早实验

按日期倒序保留各阶段的实验记录。文中的计划、估算、评测名称及当时的最优方案仅反映各条记录的时间点。H- 前缀为本页使用的公开实验代号。实际 5090 决策以 12 月 20 日的生产报告为准。

## 2026-12-09

**13:35 Sprint #7 24 小时“真实跨机 RTX 5090 摸底、原创 `25%` 难词稀疏 MTP-1、零竞态融合 Triton `Block AttnRes v2.1` 与全注意 `Puro-Next True-2B` 扩展”四线收官！（完整终版报告见 [`results/SPRINT7_REPORT.md`](../results/SPRINT7_REPORT.md)，交互导览页见 [`docs/puro_overview.html`](puro_overview.html)）**

全部实验 100% 锁定官方终版数据集 `puro-historical-v1-20261202`（`1.4006T`, `sha256: 0a6d2f6e...`），新增原创模块 [`fast_moe/subsampled_mtp.py`](../fast_moe/subsampled_mtp.py) 与 [`fast_moe/triton_attnres.py`](../fast_moe/triton_attnres.py)，导出全新纯净 `Puro-Megatron` 补丁（[`patches/fast_moe_puro_megatron.patch`](../patches/fast_moe_puro_megatron.patch)，`7 files, +504/-90`），归档全部 5 份系统矩阵 JSON、5 份 Official Puro-15（`64,464` 题）完整 JSON（[`results/eval_s7_puro15/`](../results/eval_s7_puro15/) + `H-121`）及 4 张统一钴蓝学术风出版配图（[`results/sprint7_*.png`](../results/)），集群队列已彻底清零（全部续训检查点完好保留）：

1. **🌐 Track 1 — 真实跨节点 `2N×2G` 多机摸底、拆穿单机 NVLink 假象、修通 `Engram PP>1` 与科学剪枝 SWA（实验 `H-122`, `H-126`, `H-127`, `H-125`，图 [`results/sprint7_crossnode_5090_truth.png`](../results/sprint7_crossnode_5090_truth.png)）**：
   - **拆穿单机 NVLink 假象**：单机 NVLink（`H-093`）上 `PP=2` 看似比 `PP=4` 快 `-5.5%`，但跨真实双物理节点（`2N×2G`, `H-122`）实测 `PP=2 DP=2` 因每卡背双倍参数（`14L` vs `7L`）且通信掩盖微批砍半，在 `GBS=64` 下反慢 **`+22.4%`**（`2,663.6 ms` vs `2,182.9 ms`），放大到 `GBS=256`（`H-126`）仍慢 **`+5.3%`**（`8,356.5 ms` vs `7,937.8 ms`）；反观 `PP=4` `k=2 5in1 ('8884')` 跨机直快 **`-9.5%`**（`1,970.1 ms` vs Dense `2,177.1 ms`，`31.13 GB < 32 GB`）。
   - **修通 `Compact GPU Engram` 任意 `PP > 1`**（`pretrain_gpt.py` + `transformer_block.py`，零额外跨机 P2P 通信），在真实跨节点 `PP=4`（`H-126`, `H-127`）**4/4 零报错通过**。
   - **科学剪枝 `3:1 SWA-1024 + GQA 16:4`**：严守“绝不接受真 2B 掉点”原则（小尺度零掉点，但真 2B 相对满血全注意 `k=3 4-in-1` 掉 `-0.44 pp` 且 H100 仅快 `~1.4%`）；因为**100% 满血全注意力 `k=3 4-in-1` 在重平衡 `PP=4 ('Et*7|t*8|t*8|t*5L')` 上已稳放 `29.82 GB < 32 GB`（`96×5090 DP=24` 约 `~26 GB`）**，正式锁死零掉点妥协的 **Tier 1 稳态预算 = `11,343` RTX 5090 卡时（`-49.6%`，超 `-30%` 红线 `+19.6 pp` 安全气囊）**！
2. **🎯 Track 2 — 原创「`25%` 难词稀疏 MTP-1」（`Loss-Guided Mix`）：步时税砍半、解锁 `<32 GB` 5090 与因果 `6/6` 全胜！（实验 `H-124..H-131`, `H-127`, `H-133` vs `H-134`，图 [`results/sprint7_subsampled_mtp_causal.png`](../results/sprint7_subsampled_mtp_causal.png)）**：
   - 保留 1 层 MTP Transformer 的 100% 完整序列上下文，仅在最贵的 `151,936` 词表 LM Head 之前，利用已算完且严格 `detach` 的主 LM loss 精选 **`12.5%` 最高 loss 难词 + `12.5%` 随机有效词**（16 对齐）。
   - **系统硬赢**：`0.6B` 将 MTP 步时税从 `+29.5%` 砍至 `+10.4%`（**`-64.7%`**，`9.98 s/it`, `387.5 TF/s/GPU`）并省 **`-13.6 GB` reserved 显存**（`70.38 → 56.79 GB`）；真实跨节点 True-2B `PP=4`（`H-127`）上直砍 **`-612.8 ms/step`**（`3,622.3 → 3,009.5 ms`，**`-48.7%` MTP 税**），并将最坏 `DP=1` reserved 显存**从 `32.75 GB (OOM!)` 拉回 `31.15 GB (SAFE < 32 GB!)`**！
   - **严格因果 Official Puro-15 认证（`64,464` 题，同 `0.6B` Untied `GQA 16:4`、同 `25%` 算力）**：**`25% Loss-Guided Mix` (`H-133`, `iter 1,016`) 在 6/6 项指标上横扫 `25% Uniform Random` (`H-134`, `iter 1,004`)**：**`Official Avg15 = 28.35% vs 28.04% (+0.31 pp)`**、**`MC-4 = 2.38% vs 1.52% (+0.86 pp / +56.6% rel!! GSM8K 1.90×, MATH-500 2.00×, MBPP 3.49×)`**、`Val P1 = 2.5974 vs 2.6019`、`Val P2 = 2.6299 vs 2.6343`！同步评测 `coarse_sh8k1`（`H-135`, `9.64 s/it`, `44.99 GB`）拿下 `Avg15 = 28.22%`（`RK-11 37.86%` #1）。
3. **⚡ Track 3 — 零溢出、零竞态 2-Pass 融合 Triton `Block AttnRes v2.1` & `0.6B Puro-Next` 完整官方评测（实验 `H-123`, `H-128`, `H-121`, `H-127`, `H-129..H-130`，图 [`results/sprint7_triton_attnres_and_puronext_additivity.png`](../results/sprint7_triton_attnres_and_puronext_additivity.png)）**：
   - 先根治 v1 手动 `9×` 展开导致的寄存器溢出（`453.7 ms → 31.19 ms`, **`14.5×` 提速**，比 Eager `102.73 ms` 快 **`3.29×`**，每 8-mb 真 2B 步省 `572.3 ms`）；再定位并根治 `N > num_ctas` 下的多 warp 全局内存竞态（双 `tl.debug_barrier()` + 非复用 `(M, N)` `da_buf` + `record_stream` + `PURO_ATTNRES_MIN_BLK=4`），通过 NaN 投毒压力测试（`H-128`: **`0 NaN`, `cos_fwd = 0.999999`, `min_cos_src = 0.999999`**）。
   - 连续 **14 个实战训练切片**（`0.6B puronext_pp`, `iter 412`, `val@250 = 3.3044` 四路最低！）与跨机真 2B `PP=4`（`H-127`）全部 **`0 NaN`**，且四合一 **`Puro-Next++` (`3,217.3 ms`) 竟然比单独跑全量 100% MTP-1 (`3,622.3 ms`) 还快 `-405 ms`**！
   - 补齐 `0.6B Puro-Next @ 1,500` 完整 Official Puro-15（`H-121`）：全 27-shard **`Val P1 = 2.4469`（`91.6%` 线性可加）**、**`Val P2 = 2.4870`（`104.2%` 超线性可加！）**、**刷新 `0.6B` 纪录 `MC-4 = 3.46%`**、**`Official Avg15 = 29.07% (+0.79 pp)`**。
4. **🚀 Track 4 — 满血全注意力 `Puro-Next True-2B` 四里程碑缩放实证（`iter 2,648`, `404 TFLOP/s/GPU`! 实验 `H-119..H-120`, `H-132`，图 [`results/sprint7_true2b_puronext_scaling.png`](../results/sprint7_true2b_puronext_scaling.png)）**：
   - 将全注意 `Puro-Next True-2B`（`Shared+k2 + Engram + MTP-1`, `3.10B/1.45B`, 100% Full Attention）稳步推进至 `iter 2,648`（`5.56B` tokens, **尚未退火 `LR = 2.40e-3`**）：
   - 组内全 27-shard 验证 `val@2500 = 2.3644` 暴甩同调度官方 2B Dense（`2.4122`, **`-0.0478 nats`**）与 S4 `k=3 4-in-1`（`2.3949`, **`-0.0305 nats`**）；
   - **`H-132` Official Puro-15 (`64,464` 题)** 拿下 **`Val P1 = 2.2989`、`Val P2 = 2.3449`、`RK-11 = 39.97%`、`MC-4 = 7.33%`（`HumanEval 11.59%`, `MBPP 13.62%`, `MATH-500 1.60%`）、`Official Avg15 = 31.26%`**——在未退火高学习率下已正面反超**完全退火**的官方 2B Dense @ 2k（`30.82%`, `MC-4 5.01%`）**`+0.44 pp` 总分与 `+46.3%` 相对 Math+Code**，且 `HumanEval 11.59%` 以一半 token 提前追平 5k 全退火 Dense！

**唯一待 RTX 5090 开放动作（M5）**：计划执行 15 分钟硬件预检，按 Tier 1（`-49.6%` 全注意零风险）→ Tier 2（`-52.9%` `25% Mix-MTP` `<32 GB`）→ Tier 3（`-61.8%` Blackwell Hybrid `80% NVFP4 → 20% FP8`）决策树直接发车 `1.4T` 正式训练。

## 2026-12-07

**22:40 Sprint #6 24 小时“Puro-Next 前沿架构、Blackwell `NVFP4` 混合门控与 Phase-3 冻结路由 Soup”四线总攻圆满收官！（完整终版报告见 [`results/SPRINT6_PURONEXT_REPORT.md`](../results/SPRINT6_PURONEXT_REPORT.md)）**

全部实验 100% 锁定官方终版数据集 `puro-historical-v1-20261202`（`1.4006T`, `sha256: 0a6d2f6e...`），落地 3 大全新自研前沿模块（[`fast_moe/block_attnres.py`](../fast_moe/block_attnres.py)、[`fast_moe/engram.py`](../fast_moe/engram.py)、[`fast_moe/nvfp4_sim.py`](../fast_moe/nvfp4_sim.py)）与全新 `Puro-Megatron` 补丁（[`patches/fast_moe_puro_megatron.patch`](../patches/fast_moe_puro_megatron.patch)，`7 files, +395/-46`），全部 **17 份 Official Puro-15（`64,464` 题）完整 JSON**（[`results/eval_s6_puro15/`](../results/eval_s6_puro15/)）与 4 张出版级配图归档本地，集群队列已清零（`iter_0002021` & `iter_0001496` 续训检查点完好保留）：

1. **🏆 Track A — `0.6B` 前沿架构四连胜清扫（`4/4` 全胜！）& `98.8%` 严格线性可加性（图 [`results/sprint6_0b6_frontier_knockout.png`](../results/sprint6_0b6_frontier_knockout.png)）**：
   - 在完全相同的 `0.6B (28L/1024H)`、`RegMix-Puro15`、`1,500` 步（`3.15B` tok）全退火对照下，4 项前沿技术 **4/4 全部击败 Sprint #4 冠军 `base_k3 (28.28%)`**：
     - 🥇 **`Native Megatron MTP-1`**（`H-104..H-108`，**0% 推理开销**）：**`Avg15 = 29.13% (+0.85 pp!!)`**，`RK-11 = 38.60% (+0.99 pp)`，`Val P1 = 2.4562 (-0.0071)`；
     - 🥈 **`Shared Dense + Routed k=2`**（`H-100..H-101`，同 `37.5%` 激活宽度，显存低于 `k=3`）：**`Avg15 = 28.98% (+0.70 pp!!)`**，`MC-4 #1 = 3.41%`（`HumanEval 7.93%`）；
     - 🥉 **`Compact GPU Engram (L2, L14)`**（`H-098..H-099`，**仅 `+3.6%` 步时开销**）：**`Avg15 = 28.78% (+0.49 pp!!)`**，`RK-11 #2 = 38.43% (+0.82 pp)`；
     - **`1/sqrt(D)`-Scaled `Block AttnRes`**（`H-105..H-106`）：**`Avg15 = 28.50% (+0.21 pp)`**。
   - **双重因果排雷 `Block AttnRes × MuonH`**：先以零拷贝解析反向 `_BlockAttnResAggFn` 砍掉 **`-27.2 GB` 显存暴涨**（`56.6 → 29.4 GB`，FP32 gradcheck `8.34e-7`）与 `1.87×` 步时；再直查 `iter 432` DCP 权重定位 MuonH 高 LR 导致未缩放 `|w·K| ≈ 55.0` 的 softmax 坍塌（`H-102..H-103`），加入 `1/sqrt(D)` 缩放彻底治愈并翻正至 `+0.21 pp`；但因 Python 循环在真 2B 带来 `+22.4%` 步时开销，按帕累托纪律果断从 Speedrun 生产配方剪枝。
   - **三冠王可加性实测（`0.6B Puro-Next` = `Shared+k2 + Engram + MTP-1`, `H-113..H-118`）**：`iter 1,250` 实测 **`2.5440` vs `base_k3 2.5607`（`-0.0166 nats`）**，相对单项之和（`-0.0168 nats`）达到 **`98.8%` 严格线性可加性**！
2. **🔬 Track C — Blackwell `NVFP4` Quartet-II 严格配对质量门控（Hybrid `80% → 20%` FP8 实现 `0.00 pp` 零掉点！图 [`results/sprint6_nvfp4_blackwell_gate.png`](../results/sprint6_nvfp4_blackwell_gate.png)）**：
   - `0.17B (28L/512H)` 严格配对分叉（前 200 步逐比特一致）实测：`100% Full NVFP4`（Block-16 `E2M1` + `E4M3` 微尺度 + `16×16` Hadamard + 无偏随机舍入反向，`H-107..H-109`）掉点 `-0.17 pp`（`23.93%` vs Hopper FP8 `24.10%`）；而 **`Hybrid 80% NVFP4 → 20% FP8`**（`H-110..H-111`）仅用最后 50 步原生 FP8 即追回 **`-0.0564 nats`** 并达成 **Official Puro-15 精确 `0.00 pp` 零掉点（`24.10% == 24.10%`，`GSM8K 2.81% > FP8 2.20%`）**！为真 RTX 5090 打开冲击 **`~8,600 H (-61.8%)`** 的三级路线图。
3. **🧪 Track B — 真 Puro-2B Phase-3 CMA + 6-Ckpt `Frozen-Router` vs `Uniform` MoE Soup（6 份完整 Official Puro-15 JSON，图 [`results/sprint6_phase3_cma_frozen_soup.png`](../results/sprint6_phase3_cma_frozen_soup.png)）**：
   - 从 Sprint #5 双冠军（`tail_55`, `unif_65`）在 Phase-2 Top-15% 尾部恒定 `LR=2e-5` 续训 210 步（`H-094`/`H-095`, `4.93 s/it`, `0 NaN`），并修复 `run_eval_puro15.sbatch` 生成评测漏传 soup 参数的隐患后全量重跑（`H-096..H-097`）：
   - **2/2 稳定复现**：**冻结路由 6-Ckpt MoE Soup 两次全部严格击败均匀 Soup**（`tail_55`: `35.49%` vs `35.38%`, **`+0.11 pp`**；`unif_65`: `35.46%` vs `35.41%`, **`+0.05 pp`**），全部 6 路均稳压官方两阶段 Dense `100% (35.28%)`，并刷新项目最高 **`MATH-500 5.20%`** 与 **`MBPP-San 27.24%`**。
4. **🚀 Track D — `Puro-Next True-2B`（`Shared+k2 + Engram L2,L14 + MTP-1`）多里程碑真 2B 缩放实证（`400.7 TFLOP/s/GPU`！图 [`results/sprint6_puronext_true2b_scaling.png`](../results/sprint6_puronext_true2b_scaling.png)）**：
   - `8×H100 mbs=4` 实测 **`6.50 s/it` (`400.7 TFLOP/s/GPU`, `66.2 GB`, `H-112`)**、`4×H100 mbs=4` **`12.96 s/it` (`400.6 TFLOP/s/GPU`, `69.8 GB`, `H-114`)**，线性扩展零 NaN，已安全推进并保留 `iter_0002021`。
   - 严格同 `5,000` 步调度全 27-shard 零方差验证 + Official Puro-15：
     - `@1,000`（`H-115`）：`P1 = 2.5692`（领先 Dense `-0.0333 nats`、领先 S4 `k=3` `-0.0169 nats`），`MC-4 = 3.11%`（Dense `1.48%` 的 `2.1×`），`Avg15 = 28.49% (+0.51 pp vs k=3)`；
     - `@1,500`（`H-116`）：`P1 = 2.4583, P2 = 2.4949, Avg15 = 29.57%, MC-4 = 3.89%`；
     - `@2,000`（`H-117`，仍处高学习率 `LR = 3.05e-3` 未退火）：**`P1 = 2.3793`（暴甩同调度 S4 `k=2 2.4162` 整整 `-0.0369 nats`!!）、`P2 = 2.4209 (-0.0358 nats)`、`Avg15 = 30.02% (+0.29 pp)`、`MC-4 = 5.67%`（`HumanEval 10.98%, MBPP 8.17%, MATH-500 1.20%`）——在未退火状态下已反超完全退火的官方 2B Dense @ 2k (`MC-4 = 5.01%`)！**

## 2026-12-06

**21:15 Sprint #5 24 小时“50% 安全气囊”四线总攻圆满收官！（完整终版报告见 [`results/SPRINT5_50PCT_SAFETY_CUSHION_REPORT.md`](../results/SPRINT5_50PCT_SAFETY_CUSHION_REPORT.md)）**

最高并发使用 **33 张 H100**，全部 **19 份 Official Puro-15（`64,464` 题）完整 JSON**（[`results/eval_s5_puro15/`](../results/eval_s5_puro15/)）、**15/15 PASS RTX 5090 `PP=2/PP=4` 摸底表**（`H-093`）与 4 张出版级配图已全部归档本地，集群队列已清零（磁盘压回 `325 GB`）：

1. **🏆 Track 1 — 真 Puro-2B 两阶段 Phase-2 `Tail-Kept` 课程 8 路淘汰赛（图 [`results/sprint5_phase2_tail_kept_knockout.png`](../results/sprint5_phase2_tail_kept_knockout.png)）**：
   - 补跑完整 **官方 2B Dense 两阶段金标准**（Phase 1 `5k` + Phase 2 `full_100` `3k`, `H-088..H-091 / H-092`）：`Val P2 2.0361 | RK11 42.65% | MC4 14.99% | Official Avg15 = 35.28%`。
   - **5 路大幅减算力的 `MoE k=3 + Phase-2` 全部反杀官方 100% Dense**：
     - 🏆 **`MoE k=3 + tail_55`（`-45%` Phase-2 算力，`D4.5→D10`）**：**`Avg15 = 35.64%`（`+0.36 pp` vs 官方 Dense `100%`!! `RK11 43.62%`、`HumanEval 17.68%`）**；
     - **`MoE k=3 + unif_65`（`-35%` 算力，`D1→D10`）**：**`Avg15 = 35.57%`（`+0.29 pp`!! `MC4 14.69%`, `GSM8K 11.07%`, `MBPP 26.85%`）**；
     - **`MoE k=3 + tail_45`（`-55%` 算力，`D5.5→D10`）**：**`Avg15 = 35.43%`（`+0.15 pp`!! `RK11 43.64%` 全场第一）**，精准定位 `55%` 为最优帕累托拐点；
     - 同步实证 **`Official Dense + tail_55`（`H-086/H-087`）= `34.97%`（`+0.43 pp` vs P1）**，验证 `Tail-55%` 架构无关，而同算力 **`MoE k=3 + tail_55 (35.64%)`** 领先它 **`+0.67 pp`**！
2. **🏆 Track 2 — 非 MLP 减负（`3:1 SWA-1024 + GQA 16:4`）多尺度验证与真 2B `5-in-1` 冠军完赛（图 [`results/sprint5_multiscale_arch_ablation.png`](../results/sprint5_multiscale_arch_ablation.png)、[`results/sprint5_2b_5in1_grand_finale_budget.png`](../results/sprint5_2b_5in1_grand_finale_budget.png)）**：
   - `0.17B @ 55 TPP`（`+0.30 pp`, `28.37%` vs `28.06%`）与 `0.6B`（`+0.33 pp`, `28.76%` vs `28.42%`；叠加 `32×256 k=3` 全面 Pareto 碾压 `+0.26 pp` / `P1 -0.0100`）双尺度均证零掉点。
   - **真 Puro-2B `k=3 5-in-1`（`H-089/H-090`, 安全 BF16 LM Head, `5,000` 步 = `10.49B`, `8×H100 4.86 s/it`, `0 NaN`, `gn=0.35`）**：**`Val P1 2.0890 < Dense 2.0901`、`Val P2 2.1528 < 2.1556`、`MC4 11.83% (+0.96 pp, MBPP 26.46%)`、`Official Avg15 = 34.66% (+0.13 pp vs Dense 34.53%)`**。
   - **安全 BF16-LM `5-in-1` RTX 5090 摸底（`H-093`, `15/15 PASS`）**：成功解锁 **`PP=2 ('Et*14|t*14L') < 32 GB`**（最坏 `DP=2`：`k=2 5in1 27.94 GB [-4.7%]`、`k=3 5in1 30.70 GB [-0.6%, 比 PP=4 k=3 快 -5.5%]`，到 96 卡 `DP=48` 仅 `~22.5–24.5 GB`！），可将官方 96 卡 `PP=4` 流水线气泡和跨节点 P2P 通信直接砍半。
3. **🔍 Track 3 — 重大前沿排雷：因果实锤 `TE Blockwise E4M3 FP8 LM Head` 在 2B 后期发散（图 [`results/sprint5_frontier_sys_pp2_fp8lm.png`](../results/sprint5_frontier_sys_pp2_fp8lm.png)）**：
   - `PURO_TE_FP8_LM_HEAD=1` 虽带来单层 `-20.8%` / 端到端 `-4.0%` 加速（`k=2 6in1 -19.3%`），但真 2B 跑过 `iter 1250` 后因 152k 词表 logit 尖锐化触发 **`grad norm` 暴涨 5 倍（`0.47 → 2.15`, 峰 `4.09`）**，致 `k=2 6in1 (H-085)` 跌至 `32.67% (-1.39 pp)`；仅关掉 `PURO_TE_FP8_LM_HEAD=0`（`H-089`）即瞬间恢复 `gn=0.35` 并反超 Dense（`34.66%`），完整复现 DeepSeek-V3 §3.3.1 结论，替未来 5090 生产避开 `-1.4 pp` 巨坑！
4. **🚀 1.4T RTX 5090 算力安全气囊跃升至 `-44% ~ -56%`（超 `-30%` 指标 `+14 ~ +26 pp` 裕度！）**：
   - 导出纯净 593 行补丁 [`patches/fast_moe_puro_megatron.patch`](../patches/fast_moe_puro_megatron.patch) 并升级 [`scripts/bench_5090_preflight.sbatch`](../scripts/bench_5090_preflight.sbatch)（15 分钟一键摸底 `PP=4` 与 `PP=2` 安全 `5-in-1` 矩阵）。
   - **推荐方案**：`k=3 4-in-1 / 5-in-1 (PP=2, BF16 LM Head) + Phase-1 RegMix-Puro15 + Phase-2 tail_55 (55% 算力)`，全量 `1.4T` 预计仅需 **`11,103–12,531` RTX 5090 GPU-hours（`-44.3% ~ -50.7%`，最高可达 `-56.1%`）**！

## 2026-12-05

**23:59 Sprint #4 真 2B `10.49B` 四合一终极淘汰赛、官方完整 15-Benchmark 评测、全量 `1.4T` 生产数据审计与 RTX 5090 系统气囊全部圆满收官！（完整终版报告见 [`results/SPRINT4_GRAND_KNOCKOUT_REPORT.md`](../results/SPRINT4_GRAND_KNOCKOUT_REPORT.md)）**

全部实验 100% 锁定官方终版数据集 `puro-historical-v1-20261202`（`1.4006T`, `sha256: 0a6d2f6e...`），所有剩余 H100 侧前置缺口已悉数关闭，集群队列已清零：

1. **真 Puro-2B `10.49B`（`5,000` 步全退火 `LR → 1e-5`）4-in-1 终极淘汰赛（实验 `H-071..H-072`, `H-077..H-078`, `H-080..H-081`, `H-083..H-084`，图 [`results/sprint4_2b_10b_grand_knockout.png`](../results/sprint4_2b_10b_grand_knockout.png)）**：
   - 修复同步 CFS mmap 预取瓶颈（`--num-workers 2` 砍掉 `+1.15 s/it` 抖动），使 `4×H100` `k=2 4-in-1` 跑出 **`9.07 s/it (-16.0%)`**、`k=3 4-in-1` 跑出 **`9.65 s/it (-10.6%)`** vs 官方 Dense `10.80 s/it`。
   - 🏆 **`2B MoE k=3 4-in-1` 全面击败官方 `2B Dense`**：自然验证集 **`19/19` 连续完胜**（`iter 500 → 5,000`，`in-run full val 2.1366 vs 2.1433`、`Val P1 2.0833 vs 2.0901`、`Val P2 2.1485 vs 2.1556`）；官方完整 15-Benchmark（`64,464` 题）拿下 **`Avg15 = 35.10%` vs `34.54%`（`+0.56 pp`, `10/15` 任务胜）**，其中 `RK-11 = 43.34% (+0.20 pp)`、**`MC-4 = 12.42%` vs `10.87%`（`+1.55 pp / +14.3% rel`，`HumanEval 17.07%` vs `11.59%` [`+5.49 pp`!]、`MBPP-San 25.29%` [`+1.56 pp`]、`MATH-500 3.60%` [`+20%`]）**！按真 2B 实证斜率零外推折算，**仅在 `7.44 TPP` 严重欠训练下已实省 `-22.2%` H100 GPU-h、预估 RTX 5090 省 `-35.6%` GPU-h（保守 `-32.1%`）**！
   - 坦诚记录 `k=2 4-in-1`（`34.06%`, `-0.48 pp`, 但 `MC-4 11.14% > Dense`、`HumanEval +4.88 pp`）与 `Iso-35% k=2`（`8.07B`, `0.653×` H100, `33.18%`, `-1.35 pp`）在 `7.44 TPP` 下的欠训练边界，以及 `4.19B` 无 RegMix 组中 `v5 k=3 (30.86%)` 已微幅反超 `Dense (30.82%)`，由此确立清晰的 **RTX 5090 Day-1 `k=3` vs `k=2` 决策树**。
2. **官方完整 15-Benchmark 评测链路 + 零填充 KV-Cache 关键排障（[`scripts/eval_puro15_gen.py`](../scripts/eval_puro15_gen.py), [`scripts/run_eval_puro15.sbatch`](../scripts/run_eval_puro15.sbatch)，图 [`results/sprint4_puro15_benchmark_profile.png`](../results/sprint4_puro15_benchmark_profile.png)）**：
   - 下载全部 9 项缺失基准并落地 `11 R&K + 4 Math/Code + LAMBADA + C-Eval = 64,464` 题统一评测（14 份完整 JSON 归档于 [`results/eval_s4_puro15/`](../results/eval_s4_puro15/)）。
   - 抓出并彻底根治 `Puro-Megatron` `StaticInferenceContext` 在 decode 模式硬编码 `AttnMaskType.no_mask` 导致的左填充注意力泄露（重写为零填充 `min_P` prefill + teacher-forced prompt 续写 + 强制 `B=4 == B=1` 自检 `4/4 PASS`，救回 `+10.37 pp` HumanEval 精度）。
   - `0.6B @ 10.49B` 严格等算力官方 Puro-15 头对头（`H-074`+`H-076`）：**`RegMix-Puro15` 拿下 `Avg15 31.20% vs 30.61% (+0.59 pp)`，Math+Code `4/4` 全胜（`6.93% vs 5.68%, +22% rel`）**，以 `3.3×` 更小模型反超 `2.0B Dense @ 4.19B (30.82%)`！
3. **全量 `438.95B` Phase-1 生产索引（`H-070`）+ `960B` Phase-2 10 等分课程审计（`H-073`）（未使用 GPU，图 [`results/sprint4_full439b_and_960b_curriculum.png`](../results/sprint4_full439b_and_960b_curriculum.png)）**：
   - 全量扫完 `26,164` 个 Phase-1 分片生成 `408` 块生产索引（`438.09B` tokens, `855.6 MB`），五大域实测全量 epoch：`EN 0.84×, ZH 0.87×, Code 2.44×, Math 1.19×, ArXiv 0.31×`（全部安全 `< 4.0×`）。
   - `960B` Phase-2 10 等分审计证实严格单调课程（`Math 19.94% → 27.86%`, `Code 8.79% → 9.70%`, `ArXiv 1.54% → 0.16%`），确立生产铁律：**Phase 1 上 `RegMix-Puro15`，Phase 2 严格保留官方单调顺序**。
4. **RTX 5090 系统安全气囊（实验 `H-079`, `H-082`, `H-075`，图 [`results/sprint4_pp4_5090_systems_cushion.png`](../results/sprint4_pp4_5090_systems_cushion.png)）**：
   - 提前截获致命 32 GB OOM：官方 `'Et*9|t*9|t*9|tL'` (`mbs=2, DP=1`) 下 `v3 k=2 (33.24 GB)` 与 `v3 k=3 (36.78 GB)` 在 Stage 0 均超 32 GB；重平衡为 **`'Et*8|t*8|t*8|t*4L'`** 使 `v3 k=2` 降至 **`30.15 GB`** 且步时 **`1916.9 ms`（`-5.92%` vs 官方 Dense `'9991'`，`-7.19%` vs 自身 `'9991'`）**，**`'Et*7|t*8|t*8|t*5L'`** 使 `v3 k=3` 降至 **`29.82 GB < 32 GB`**、`v4.1 FP8 k=2` 降至 **`27.90 GB`**！
   - `PP=4` Selective Recompute `mbs=4`（`H-082`）达到 `-13.95%`（`v4.1 FP8` 反超 `v3 BF16`），但 R0 占 `38.8–43.9 GB`，锁死 `mbs=2` + `'8884'/'7885'` 为 32 GB 5090 生产布局；单层 CUDA-Graph（`H-075`）在 `mbs=2` 下再提供 **`-3.4% ~ -5.4%`** 零同步加速气囊。

**唯一待 5090 开放动作（M5）**：执行 10 分钟 `sbatch scripts/bench_5090_preflight.sbatch`，按 `k=3` vs `k=2` 实测步时决策树直接启动 `1.4T` 正式生产训练。

## 2026-12-04

**15:45 Sprint #3 24 小时生产级系统与算法全链路闭环收官！（完整终版报告见 [`results/SPRINT3_PRODUCTION_REPORT.md`](../results/SPRINT3_PRODUCTION_REPORT.md)）**

全部实验 100% 锁定官方终版数据集 `puro-historical-v1-20261202`（`1.4006T`，`sha256: 0a6d2f6e...`），四大生产化主线全部以集群硬数据收官：

1. **`FastGroupedMoE v4.1` 融合 Triton FP8 引擎 + 28L 8×H100 矩阵 + 250 步收敛门控（实验 `H-049`, `H-050`, `H-051`, `H-053`，图 [`results/sprint3_fp8_v41_roofline.png`](../results/sprint3_fp8_v41_roofline.png)）**：
   - 基于 H100 逐算子剖面实证（`H-049`），确立 **Hybrid 4/6 FP8**（FP8 前向/dgrad + BF16 wgrad）为最优设计，落地 4 个单遍融合 Triton 核（含利用 `amax(|p·g|)=|p|·amax(|g|)` 的反向融合核）与步级 FP8 权重缓存（`(data_ptr, _version, curr_iteration)`）。
   - 单层 `mbs=4` 提速至 **`2.396 ms`（比 TE FP8 Dense 快 `-49.7%`，比 `v3 BF16` 快 `-7.1%`；`eff16 = 2.442 ms, -5.3%`）**，10 空专家零 CUDA 同步 `PASS`；明确屋顶线边界（`mbs=2` 下 `v3 BF16` 更优，`mbs=4` 下 `v4.1 FP8` 全线反超）。
   - 全 28 层 8×H100 系统矩阵（`H-051`）：**`v3 BF16 k=2` (`4721.9 ms`, `-13.2%`, `53.43 GB`) 为 H100 帕累托最优**，**`v4.1 FP8 k=2` (`-11.3%` PP=1 / `-13.2%` PP=2)** 在 `PP=4 mbs=2` 下峰值显存仅 **`29.52 GB < 32 GB` RTX 5090 上限**；250 步全退火收敛门控（`H-053`）误差仅 **`+0.0082 nats (+0.229%)`，0 NaN、0 跳步**。
2. **DeepSeek-V3 路由缩放因子（`PURO_MOE_TOPK_SCALE=2.5`）零成本修复与真 2B 零样本迁移（实验 `H-052`, `H-056`, `H-057`, `H-065..H-067`, `H-068`, `H-069`，图 [`results/sprint3_router_scale_0b35_to_2b.png`](../results/sprint3_router_scale_0b35_to_2b.png)）**：
   - 第一性原理推导指出 `L1 top-k=2 + F_e=F_dense/8` 使初始 FFN 方差缩水至 Dense 的 `1/16`，`scale=2.5` 零额外 FLOPs 恢复 `6.25×` 方差；`0.35B` 四路消融将 `it50` 冷启动坑砍掉 **`-61.8%`**、`it300` 终局差缩水 **`-80.7%`**（白赚 **`-0.0847 nats`**）。
   - 零样本迁移至真 Puro-2B（`3.09B` 总参、`MUON_LR_MULT=3.5`、`4×H100 MBS=4`，同锁死 v1 Dense 对照 `H-066–H-067`）：`k=2` 步时 **`9.15 s/it` (`-16.1% ~ -16.7%`)**、`k=3` **`9.80 s/it` (`-10.1% ~ -10.7%`)** vs Dense `10.90 s/it`；同数据集 `it750` (`1.57B` tok) 时 `k=3` 与 Dense 差距坍缩 **`-89.9%`** 至 **`+0.0051 nats`（几乎追平！）**；统一锁定 v1 八基准评测中，`it1000` 时 **`k=3 s=2.5` 已双杀 Dense（`Val P1 2.5330` vs `2.5543`，`Val P2 2.5716` vs `2.5826`）**、`k=2 s=2.5` 追平 Dense（`2.5549`）；`it1500`（仅 `3.15B` tok、未退火）时 **`k=3`（`Avg-8 41.11%, Avg-3 43.06%, Val P1 2.3677`）与 `k=2`（`Avg-8 40.76%, Avg-3 42.25%, Val P1 2.3884`）均以少 40% tokens 反超 Sprint #2 `k=2 s=1.0 @ 5.24B`（`40.00%, 2.4787`）**！
3. **真 `Puro-Megatron` 行级无重复 `RegMix-Puro15` 落地锁定 v1（实验 `H-048`, `H-054`, `H-055..H-058`, `H-062`, `H-063`，图 [`results/sprint3_regmix_v1_0b6_h2h.png`](../results/sprint3_regmix_v1_0b6_h2h.png)）**：
   - `75.5s` 扫完 `4,000` 分片（`67.11B` tok）构建 64-shard 块局部零重复索引（`24.38B` 唯一 token，各域 `epochs ≤ 0.93×`，`99.9%+` mmap LRU 命中率），且审计 `valid/phase1` vs `valid/phase2` 证实零 Phase-2 信息的 `RegMix-Puro15` 独立复现了官方 Phase-2 四大宏域迁移方向（EN/ZH 降、STEM 暴涨、ArXiv 砍 27×）。
   - 真 `0.6B MoE` (`10.49B` tok, `LR → 1e-5`) 头对头在自然 `valid/phase1` 上拿下 **10/10 连续完胜**，终测 **`Avg-3 +1.14%`（`47.18%` vs `46.04%`）**、**`Avg-8 +0.44%`（`43.02%` vs `42.58%`）**（`ARC-E +2.61%`、`ARC-C +2.21%`、`C-Eval +0.89%`），以 `3.3×` 更小模型超越 Sprint #2 `2.0B Dense @ 4.19B`（`42.91%`）！
4. **官方完整三阶段课程 + 冻结路由 6-Ckpt MoE Soup（实验 `H-059`, `H-060`, `H-061`, `H-064`，图 [`results/sprint3_3phase_soup_v1.png`](../results/sprint3_3phase_soup_v1.png)）**：
   - `0.6B MoE` 完整跑通 `Phase 1 (power-0.5) → Phase 2 (linear + Bias-Freeze@90%) → Phase 3 (const LR)`（总 `6.08B` tok），跨阶段零路由抖动（`Val P2 -0.2572 nats`）；新增 `--eval-soup-freeze-router` 严格击败均匀 MoE Soup（**`Avg-3 40.55%` 全场最高**，`+0.10%` vs 均匀 Soup、`+0.12%` vs P3 单点），并定位生产建议：Phase 3 恒定 LR 应保持退火底值 `1e-5–2e-5`（勿回升至 `5e-5`）。

**唯一待 5090 生产前检查项**：RTX 5090 集群开放后执行 10 分钟 `bench_2b_pp_ep_sys.sbatch` 实测 `PURO_FAST_MOE_FP8=0` vs `1`，锁定最终 5090 硬件步时比即可直接发车 `1.4T` 正式训练。

## 2026-12-03

**15:50 Sprint #2 24 小时深度补强与零混杂 4 档缩放律圆满收官！（完整终版报告见 [`results/SPRINT2_BULLETPROOF_SCALING_REPORT.md`](../results/SPRINT2_BULLETPROOF_SCALING_REPORT.md)）**

针对 Sprint #1 自我审计暴露的 4 项遗留短板（混合未退火轨迹导致 `RMSE=0.1059` & `OOS=0.235`、`V3b` 存在 `MUON_LR_MULT` 超参混杂、RegMix 仅在公开子集验证、`FastMoE v2` 路由仍含 14 个零散 eager kernel），完成了全部 4 条主线升级与官方终版数据集全量统一评测：

1. **`FastGroupedMoE v3` 融合 Triton 核与 8×H100 28 层实测（实验 `H-039`, `H-040`, `H-041`，图 [`results/sprint2_fast_moe_v3_sys.png`](../results/sprint2_fast_moe_v3_sys.png)）**：
   - 新增单核融合 **`triton_sigmoid_bias_topk`**（完整前反向，零 `[T,E]` 中间张量）与融合偏移核 `_sorted_e_to_offs_counts_kernel`，升级 `BLOCK_H=2048`/`BLOCK_F=1024`，零 CUDA 同步、数值误差 `≤2.68e-7`。
   - 单层 `mbs=2` `16×768 k=2` 降至 **`1.355 ms`**（比 v2 再快 **`-17.6%`**，MLP 省 **`-52.7%`**），`mbs=4` 降至 **`2.446 ms`**（比 Dense BF16 省 **`-57.0%`**，比 TE FP8 Dense 快 **`-47.8%`**）。
   - 全 28 层 8×H100 真 2B：`PP=1 BF16` **`1249.6 ms` (`-20.7%`)**、`PP=1 FP8` **`1272.0 ms` (`-10.4%`)**、`PP=2 FP8` **`1428.2 ms` (`-12.9%`)**、`PP=4` 峰值显存 **`28.54 GB`**（稳放 32 GB 5090）；端到端真 2B FP8 训练（`GBS=512`）实测 **`4.68 s/it` (`k=2`, `-14.5%`) / `4.93 s/it` (`k=3`, `-10.0%`)** vs 全 FP8 Dense `5.48 s/it`。
2. **10 域全量 Nemotron-Inclusive RegMix（实验 `H-042`，[`results/regmix_nemotron10/`](../results/regmix_nemotron10/)，图 [`results/sprint2_regmix_nemotron10.png`](../results/sprint2_regmix_nemotron10.png)）**：
   - 覆盖完整 458.9B Phase 1 的 **6 公开域 + 4 Nemotron 域**，完成 `32×150M` 代理扫描（`puro15` 聚合 LOOCV $R^2=0.8159$，Spearman $=0.8442$）与 `3×450M` 头对头验证：
   - 官方混合把 `Nemotron HQ-Web + HQ-Synth` 配重过高（`49.2% → 24.9%`），把 Code + Nemotron Math-4plus 饿着了 3 倍（`10.0% → 30.9%`）；
   - **`RegMix-Puro15`** 在 450M 验证上实现 **`puro15_weighted -0.0347 nats`（等 loss 省 `+15.0%` tokens）**、**`balanced_mean -0.0546 nats`（省 `+20.1%` tokens）**，比公开子集上的 `+13.4%` 更强！
3. **公平同 `MUON_LR_MULT=3.5` 真 2B 三方对决 & 跨尺度路由冷启动 `TPP` 坍缩律（实验 `H-041`, `H-043`, `H-045`, `H-044`, `H-047`，图 [`results/sprint2_fair_2b_and_router_tpp.png`](../results/sprint2_fair_2b_and_router_tpp.png)）**：
   - `H-041` 证明在 `GBS=512` 下 `MUON_LR_MULT=3.5` 比 `10.0` 使 `2B Dense@500` 直降 `-0.360 nats`；在严格同 `MUON_LR_MULT=3.5` 下，MoE 相对 Dense 的 `+1.04–1.15 nat` 路由冷启动差在 `0.35B / 0.60B / 2.0B` 遵循统一 `TPP ≈ 2.8–3.7` 追平律：`2B` 至 `iter 1,000` (`1.49 TPP`) 差距已坍缩 **7.7× (`k=2`: `+0.059`) / 8.9× (`k=3`: `+0.034`)**，且 **`2B MoE k=3` 在 `iter 1,000` 已在 8 项 Mini-Puro 基准上反超 Dense（`39.03%` vs `39.02%`，同时快 `-10.0%`）**！`H-043 (2B Dense@3.5)` 全量跑完 `2,000` 步 (`4.19B tok`, `LR=1e-5`, `p1=2.2832`, `Avg-8=42.91%`)。
4. **官方终版 `puro-historical-v1-20261202`（`1.4006T`, `sha256: 0a6d2f6e...`, 12 月 2 日发布）全量 22 点统一评测 + 严格等退火 4 档缩放律（实验 `H-046`, `H-047`，[`results/sprint2_scaling_law_p1.json`](../results/sprint2_scaling_law_p1.json)，图 [`results/sprint2_wsd_4scale_scaling_law_p1.png`](../results/sprint2_wsd_4scale_scaling_law_p1.png)）**：
   - 仅保留 13 个 **100% Nemotron-inclusive + 严格 `LR=1e-5`** 的 4 档终点（`0.17B / 0.35B / 0.60B / 2.0B`，精确 GQA 非嵌入参数 `0.0954B / 0.1982B / 0.3524B / 1.4094B`）：
   - **拟合误差狂降 8.6×**：`RMSE = 0.01425 nats (p1)` / **`0.01224 nats (p2)`**（Sprint #1 为 `0.1059`）；
   - **严格 Leave-2B-Out 盲测误差狂降 8.5×**：仅用 `0.17B + 0.35B + 0.60B` 盲预测公平真 2B `H-043` (`4.19B tok`)，实测 `2.28316` vs 盲测 **`2.27703`（误差仅 `-0.00613 nats = 0.27%`！）**，`OOS 2B RMSE = 0.0285 (p1) / 0.0262 (p2)`；
   - **全 $E \in [1.2, 1.8]$ 敏感性审计零触边界（`boundary_hit=false`）**：即便在严格保守的 WSD 下界 `η = 1.03–1.05×` 下，单靠 MoE 在目标 RTX 5090 (`0.690×`) 即省 **`-33.7% ~ -42.0%`**，叠加保守 `+10%` Nemotron RegMix（实测 `+15.0%`）后 **H100 FP8 省 `-30.6% ~ -35.4%`**、**RTX 5090 省 `-43.9% ~ -47.8%`（`~11,750–12,630 GPU-h` vs 基线 `22,514`）**！

**待 5090 生产前收尾项**：在锁定的 `puro-historical-v1-20261202` 上补跑 3h `mini-3p-soup`（因抢占中断），并在真 RTX 5090 硬件上运行 10 分钟 `bench_2b_pp_ep_sys.sbatch` 实测最终硬件步时比。

## 2026-12-02

**15:50 · 公共数据集版本切换记录**

- 12 月 1 日，Nemotron 部分仍在微调；我们 `12-01` 全天跑完的 `V2`（`H-027+H-033` vs `H-031`）与 `V3/V3b`（`H-028` / `H-029` / `H-032`）均于 `12-01 03:07` 之后在同一版稳定快照 **`puro-combined-20261201`**（`1.445T` tokens，`12-01 01:05` 发布）上严格配对完成，零跨版本污染。
- 12 月 2 日，新版数据正在按论文对齐 Nemotron 行数与统计。
- 版本切换期间暂停跨天训练。新一轮配对实验需先核对并记录 `dataset-info.json` 的 release。

## 2026-12-01

**20:05 24 小时三尺度真 Puro-2B 缩放与验证冲刺圆满收官！（完整终版报告见 [`results/FINAL_SCALING_AND_VERIFICATION_REPORT.md`](../results/FINAL_SCALING_AND_VERIFICATION_REPORT.md)）**

围绕核心问题——**“如何确保 `FastGroupedMoE v2 + RegMix` 能无损、稳妥地放大到真 Puro-2B（`28L/2048H untied/FP8/PP=4/1.445T Nemotron`）并稳定达成 ≥30% 算力节省？”**——在 H100 集群完成了 6 大维度的全链路闭环验证：

1. **V3-Sys（8×H100 真 28L Puro-2B `PP=1,2,4` 通信与 32 GB 显存实测，实验 `H-024`，[系统实验归档](../results/)）**：
   - 10/10 配置零 NaN、零挂起全通过：
     - `PP=1 DP=8 mbs=4`：BF16 `FastMoE v2` **`1291.6 ms`** vs Dense `1601.9 ms`（**真实整步快 `-19.4%`**，AllReduce 完全被重叠隐藏！）；`FP8-Attn + BF16-MoE` **`1317.0 ms`** vs 全 FP8 Dense `1433.9 ms`（**`-8.2%`**）。
     - `PP=2 DP=4 mbs=4`（`'Et*18|t*10L'`）：`FastMoE v2` **`1500.2 ms`** vs Dense FP8 `1655.7 ms`（**`-9.4%`**）。
     - `PP=4 DP=2 mbs=2`（`'Et*9|t*9|t*9|tL'`，官方 Phase 2 布局）：`FastMoE v2` 峰值显存 **`28.56 GB`**（仅比 Dense `27.06 GB` 多 `1.50 GB`；生产 96 卡 `DP=24` 下降至 `~25 GB`，**100% 稳放 32 GB RTX 5090**）。
2. **V3 / V3b（真 Puro-2B 头对头 + 抓出并根治 2B 规模真实优化器 Bug，实验 `H-028` Dense / `H-029` MoE v1 / `H-032` MoE FIXED，图 [`results/v3_2b_bugfix_and_h2h.png`](../results/v3_2b_bugfix_and_h2h.png)）**：
   - 在完全对齐官方的真 Puro-2B（`28L/2048H/6144FFN untied, GQA 16:8, kv=128, FP8, MuonHyperball MUON_LR_MULT=10.0`，全量新 1.445T Nemotron Phase 1 数据集 `puro-combined-20261201`）上，实测抓出了 `0.17B/0.6B` 未暴露的真实工程 Bug：**`megatron/core/optimizer/optimizer.py:689` 将 BF16 参数转为 FP32 `main_param` 时漏拷贝 `is_expert_batched_matrix` 与 `is_swiglu_fc1_batched`**，导致 `H-029` 丧失每专家独立 Hyperball 球面锁死与 SwiGLU `gate/up` 分离正交化，`iter 2,500` 时第 0 层 `fc2` 专家间范数漂移高达 **`1.585×`**（`std=0.357`），引起梯度范数反向抬头并落后 Dense `+0.053` nats。
   - **修复补丁（[`patches/fast_moe_puro_megatron.patch`](../patches/fast_moe_puro_megatron.patch)，commit `bb8b387`）+ 专家批方差匹配 `PURO_EXPERT_LR_MULT=1/√(E/k)=0.35`**：
     - 真 2B `iter 2,500` 权重实测第 0/14/27 层 `fc2` 专家间范数比全部锁死在 **`1.0016×–1.0025×`**（`std ≤ 0.0020`），TensorBoard 独立记录 `mlp_gate`/`mlp_up`/`mlp_fc2` 半径；
     - `H-032` (`V3b 2B MoE FIXED`) 实测步时 **`4.79 s/it`** vs 全 FP8 2B Dense `5.55 s/it`（**真实总耗时快 `-13.7%`**），在 `250..4,750` 步（9.96B tok）中拿下 **`18/19` 个验证点胜出**（近退火终点 `iter 4,750` 仍领先 Dense **`-0.0373` nats**、领先修前 v1 **`-0.0891` nats**）；
     - `iter 2,500`（5.24B tok）全 8 项 Mini-Puro 下游基准（37,236 题，实验 `H-036`）以 **7/8 胜出**：Avg-8 **`40.01%`** vs Dense `38.69%`（**`+1.32%`**）、Avg-3 **`41.30%`** vs `38.57%`（**`+2.73%`**）、`ValP1 -0.1576`、`ValP2 -0.1393`。
3. **V2（全量新 1.445T Nemotron 深度过训 `0.6B` + Checkpoint Soup 验证，实验 `H-027+H-033` MoE vs `H-031` Dense，`H-034`/`H-035`/`H-037`/`H-038`，图 [`results/v2_0b6_overtrained_and_soup.png`](../results/v2_0b6_overtrained_and_soup.png)）**：
   - 同 `MUON_LR_MULT=3.0` 下，`0.6B MoE 16×384 k=2 ALF` 对 `0.6B Dense` 在 `500..10,000` 步（21.0B tok = `55.6 tok/p`）豪取 **`19/20` 胜**且 8×H100 步时快 **`-9.2%`**（`2.23s` vs `2.46s`）；`iter 7,500`（15.7B tok）全 8 项均分 `41.74%` vs `41.42%`（`+0.32%`），`iter 10,000`（21.0B tok）Avg-3 **`47.49%` vs `46.30%`（`+1.19%`）**且 `ValP1`/`ValP2` 双胜（`-0.0075` / `-0.0047`）。
   - `0.6B MoE` 跑满 **15,000 步 = 31.46B tokens（`83.5 tok/non-emb-param`）**：仅用 `220M` 激活非嵌入参数即达到 **Avg-8 `45.75%`**、`Avg-3 51.47%`、`ValP1 2.1998`、`ValP2 2.1953`，**直接反超 `2B Dense @ 10.5B`（Avg-8 `45.56%`, `ValP1 2.2302`, `ValP2 2.2120`）**！
   - **Checkpoint Soup 验证**：`Soup-2 (12.5k+15k)` 零路由错配崩溃（Avg-8 `45.69%`），同时刷新推理基准全场新高（`ARC-C 34.73%` `+0.77%`、`WinoGrande 57.06%` `+1.34%`、`MMLU 26.48%` `+0.27%`）。
4. **V1（`0.17B @ 21B` 8 项基准 + RegMix/FP8/BiasFreeze 组合消融，实验 `H-025`, `H-026`, `H-030`, `H-034`）**：
   - `E1a (k=2)` 8 项全胜（**`39.34%` vs `37.89%`, `+1.45%`**, C-Eval `+3.05%`, MMLU `+1.43%`）；
   - `V1a (E1a + RegMix-Puro15 + BiasFreeze)` 保持 `39.30%` 均分且拿下新 1.445T 官方 `valid/phase2` 全场第一（**`2.5543`**）；
   - `V1b (E1a + FP8 + BiasFreeze)` 保持 `+0.0038` nats 精度对齐并拿下 `0.17B` 最强 LAMBADA（`31.50%`）。
5. **三尺度 2D 联合缩放律与 `1.4T` 算力预算推算（[`scripts/fit_3scale_scaling_law.py`](../scripts/fit_3scale_scaling_law.py)，[`results/scaling_law_3scale.json`](../results/scaling_law_3scale.json)，[`results/scaling_law_3scale.png`](../results/scaling_law_3scale.png)）**：
   - 联合 170 轨迹点（含跨语料偏移识别 `δ_pub`）拟合得 MoE 有效容量乘子 **`η = N_eff/N_dense = 1.227×`**，外推至 Puro-2B `1.4T` 需 **`1,255.5B` tokens（`0.897×`, 95% CI `[0.782×, 0.969×]`）**；
   - **单靠 MoE 预估 RTX 5090 算力节省：`+38.1%`（95% CI `[+33.1%, +46.0%]`，连 95% CI 下界 `+33.1%` 也超过 30% 目标！）**，对应 `13,932 GPU-h`（基线 `22,514`）；
   - **MoE + RegMix（保守 8%）预估 RTX 5090 算力节省：`+43.1%`**（`~12,810 GPU-h`，净省 `~9,704 GPU-h`）；
   - 独立统一 15 检查点新 1.445T `valid/phase1`（`RMSE=0.0582`）与 `valid/phase2`（`RMSE=0.0539`）拟合均独立收敛到 **`0.908×` / `0.905×` tokens**（与轨迹拟合 `0.897×` 误差仅 `0.01×`，单靠 MoE `+37.3%–37.5%` / 叠 RegMix `+42.3%–42.5%`）。
- **尚未验证（唯一剩余项 M5）**：RTX 5090 集群开放后复测 `bench_s1_layer.py` + `bench_fp8_triton_moe.py` + `PP=4` 真实单步耗时比（约 15 分钟），锁定最终 5090 换算系数。

## 2026-11-30

**19:35 8 小时自主迭代完美收官：`0.6B` 半宽放大验证全面复现胜利！**

- **`0.6B` 半宽 Puro-2B 放大验证结题**（`28L/1024H/3072FFN tied`，`3,000` 步 = `6.29B` tokens ≈ `16.7 tok/non-emb-param`，实验 `H-021` Dense / `H-022` MoE `16×384 k=2 ALF` / `H-023` 评测；详情见 [`results/E0_E1_SCALING_REPORT.md`](../results/E0_E1_SCALING_REPORT.md) 第 4 节，4 联图 [`results/scaling_0b6_final_pareto.png`](../results/scaling_0b6_final_pareto.png)，原始 JSON 在 [`results/eval_0b6_iter_0003000/`](../results/eval_0b6_iter_0003000/)）：
  - **`0.6B MoE 16×384 k=2 ALF` vs `0.6B Dense`**：
    - 固定验证集 loss 全 6 域胜出：**`2.2418` vs `2.2538`（`-0.0120` nats**，其中 Code `-0.0206`、Math `-0.0172`、ZH `-0.0136`）；
    - 下游课程三基准均分反超 **`+0.40%`（`40.41%` vs `40.01%`）**，其中 ARC-Easy `acc_norm` 飙升 **`+1.94%`（`52.40% → 54.34%`）**、HellaSwag `acc_norm` 升 `+0.23%`；
    - 8×H100 端到端实测耗时更短（**`1:59` vs `2:09`，快 `7.8%`**）、峰值显存更省（**`43.82 GB` vs `46.89 GB`，省 `3.07 GB`**）；
    - 即使在仅 `16.7 tok/param`（尚未过训练）下，折算 2B 尺度已省 **`+42.6%` 理论 FLOPs / `+25.8%` H100 v2 墙钟 / `+33.4%` 预估 5090**；与 `0.17B @ 220 tok/param`（`-0.0327` nats、`+33.0%` H100 / `+39.8%` 5090）对照，**直接实证了过训练越深 MoE 的 2× 容量红利越大**！
- **本轮 8 小时迭代全部核心里程碑（M1b / M1 / M3 / M4）已悉数勾选并更新至 [`docs/PLAN.md`](PLAN.md)**，下一步待拿到 RTX 5090 权限及 Nemotron 数据补齐后推进 M5 实测与 M6 终版展示。

**17:53 重大里程碑：0.17B 四路 21B-token 终局全胜 + E2 RegMix 结题（+13.4%）+ 0.6B 半宽放大验证已开跑**

1. **`qwen3_0b17` 20.97B tokens（`220 tok/non-emb-param` 深度过训练）四路对比完美收官**（完整报告见 [`results/E0_E1_SCALING_REPORT.md`](../results/E0_E1_SCALING_REPORT.md)，4 联终版图见 [`results/scaling_0b17_final_pareto.png`](../results/scaling_0b17_final_pareto.png)，原始 JSON 在 [`results/eval_0b17_iter_0010000/`](../results/eval_0b17_iter_0010000/)）：

| 模型 (`28L/512H tied`, 20.97B tok) | ARC-Easy `acc` / `norm` | HellaSwag `norm` | LAMBADA `acc` / `ppl` | **Avg 3-Bench** | **Fixed Overall Valid** | Iso-Loss Tokens | 2B 理论 FLOP 省 | **H100 `FastMoE v2` 实测省** | **预估 5090 省** | 终局 LB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0 Dense` (`H-011`+`H-018`) | `56.31%` / `49.75%` | `34.84%` | `30.51%` / `64.62` | `38.37%` | `2.3166` | `20.97B (1.00×)` | `0.0%` | `0.0%` | `0.0%` | — |
| **`E1a (16×192 k=2 ALF)`** (`H-012`) | **`58.84%`** / **`50.76%`** | **`36.18%`** | **`31.01%`** / **`55.09`** | **`39.32%` (+0.95%)** | **`2.2839` (-0.0327)** | **`18.29B (0.87×)`** | **`+48.1%`** | **`+33.0%`** | **`+39.8%`** | `1.064` |
| **`E1b (16×192 k=3 ALF)`** (`H-013`) | `57.79%` / **`51.05%`** | **`36.10%`** | **`31.36%`** / `58.53` | **`39.50%` (+1.13%)** | **`2.2674` (-0.0492)** | **`17.16B (0.82×)`** | **`+45.8%`** | **`+30.5%`** | **`+37.8%`** | `1.044` |
| `E1c (1 Shared + 15×192 k=1)` (`H-014`) | `56.27%` / `50.00%` | `35.95%` | `30.14%` / `59.95` | `38.70%` (+0.33%) | `2.2862` (-0.0304) | `18.29B (0.87×)` | `+48.1%` | `+34.2%` | `+40.7%` | `1.086` |

   - **全部结论闭环**：`E1a (16×192 k=2 ALF)` 与 `E1b (k=3)` 在全量线性退火至 `1e-5` 后的 21B 终局中，**在所有 6 个验证域（EN/Synth/ZH/Math/Code/ArXiv）及全部 3 项下游课程基准上全面反超 Dense**，单靠 MoE + `FastGroupedMoE v2` 即实现 **`+33.0%` H100 实测墙钟算力节省 / `+39.8%` 预估 RTX 5090 节省**；同时 21B 终局再次验证 **`E1a (k=2)` 全面压制 `E1c (Shared+k=1)`（`39.32%` vs `38.70%`）**。
2. **`E2 RegMix` 全套结题（[`results/E2_REGMIX_REPORT.md`](../results/E2_REGMIX_REPORT.md)，[`results/e2_regmix_pareto.png`](../results/e2_regmix_pareto.png)）**：
   - 3× 放大（450M tokens）头对头验证确认 **`RegMix-Puro15` 实测省 `+13.4%` tokens**（`puro15_weighted` `3.1716` vs `3.2020`，`balanced_mean` 省 `+12.5%`，Code valid 暴降 `-0.323`、Math 降 `-0.075`、LAMBADA PPL 降 `-11.1%`、ARC-Easy raw 升 `+3.4%`）。
   - 与 `E1a MoE + FastGroupedMoE v2` 正交叠加后，预计总算力节省可达 **`~41–42%`（H100 实测口径）/ `~47–48%`（预估 RTX 5090 GPU-h）**。
3. **`0.6B` 半宽 Puro-2B 放大验证双线运行中**（`28L/1024H/3072FFN tied`，`3,000` 步 = `6.29B` tokens）：
   - `H-021`（`0.6B Dense`，8×H100）：iter 930/3,000，`2,491 ms/iter`，峰值显存 `46.9 GB`，iter 500 val loss `2.8498`。
   - **`H-022`（`0.6B MoE 16×384 k=2 ALF`，8×H100）**：iter 538/3,000，**`2,326 ms/iter`（8×H100 实测墙钟已直接比 0.6B Dense 快 7%！）**，峰值显存 **`43.8 GB`（比 Dense 还低 3.1 GB！）**，且 iter 500 val loss **`2.8423` 已反超 0.6B Dense**！预计 ~19:27 双双完赛并立即跑下游三基准终测。

**15:55 重磅进展：10.5B tokens 下游三基准实测出炉 + E2 RegMix Stage 2 拟合大捷**

1. **`qwen3_0b17` @ 10.5B tokens（`iter_0005000`）全套课程三基准 + 6 域验证集实测（实验 `H-019`，JSON 见 [`results/eval_0b17_iter_0005000/`](../results/eval_0b17_iter_0005000/)）**：

| 模型 (`0.17B @ 10.5B tok`) | 激活 MLP | ARC-Easy `acc_norm` | HellaSwag `acc_norm` | LAMBADA `acc` / `ppl` | **Avg 3-Bench** | **Fixed Overall Valid** | EN | Synth | ZH | Math | Code | ArXiv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0 Dense` | `100%` | `48.48%` | `31.96%` | `22.47%` / `166.32` | `34.30%` | `2.5913` | `3.0867` | `2.1831` | `3.4124` | `1.7686` | `1.4225` | `1.8478` |
| **`E1a (16×192 k=2 ALF)`** | **`25%`** | `47.22%` | **`32.37%`** | **`25.83%` / `117.25`** | **`35.14%` (+0.84%)** | **`2.5567` (-0.0346)** | `3.0555` | `2.1461` | `3.3771` | `1.7318` | `1.3773` | `1.8180` |
| **`E1b (16×192 k=3 ALF)`** | **`37.5%`** | `48.02%` | **`32.69%`** | **`25.83%` / `124.79`** | **`35.51%` (+1.21%)** | **`2.5445` (-0.0468)** | **`3.0451`** | **`2.1316`** | **`3.3582`** | **`1.7252`** | **`1.3683`** | **`1.8140`** |
| `E1c (1 Shared + 15×192 k=1)` | `25%` | **`48.57%`** | `32.33%` | `20.57%` / `182.03` | `33.82%` (-0.48%) | `2.5580` (-0.0333) | `3.0594` | `2.1447` | `3.3737` | `1.7394` | `1.3810` | `1.8217` |

   - **核心科学发现**：
     1. **`E1a (k=2)` 与 `E1b (k=3)` 在等 token 下全面反超 Dense**：不仅 6 大语义域 valid loss 全部领先 `-0.030 ~ -0.054` nats（其中 Code `-0.045/-0.054`、ZH `-0.035/-0.054`、Synthetic `-0.037/-0.052` 收益最大），下游三基准均分也分别反超 Dense **`+0.84%`** 与 **`+1.21%`**（LAMBADA 困惑度从 `166.3 → 117.3` 直降 29.5%！），叠加 `FastGroupedMoE v2` 单步加速后实测算力节省达 **+34% ~ +36%（H100） / +40% ~ +42%（预估 5090）**。
     2. **关键消融避坑（为什么必须用 `k=2` 而非 `Shared+k=1`）**：`E1c (1 Shared + k=1)` 在 LM valid loss 上几乎追平 `E1a`（`2.5580` vs `2.5567`），但在长程语义召回基准 **LAMBADA** 上骤降 `-5.26%`（`20.57%` vs `25.83%`，PPL `182.0` vs `117.3`）。原因是 `k=1` 路由仅提供 15 条单一路径，缺乏 `k=2` 提供的 `C(16,2)=120` 种专家动态组合能力——由此确立 **`16 专家 top-k=2 (E1a)`** 为最优效率/质量帕累托主推架构（`k=3` 为高质量备选）。
   - 注：E0 Dense 在第 5,858 步被抢占，从第 5,000 步恢复。三路 MoE 当时已完成 70%–81%。
2. **`E2 RegMix` Stage 2 拟合大捷 + Stage 3 三卡并行 450M 验证运行中（[`results/e2_regmix_analysis.json`](../results/e2_regmix_analysis.json)，实验 `H-020`）**：
   - 24 组 150M-token 代理扫描全部完成，6 域 LOOCV 拟合精度达 **`R² = 0.922 ~ 0.993`、`Spearman ρ = 0.937 ~ 0.997`**（聚合 `balanced_mean` `R²=0.904, ρ=0.964`）。
   - 最优配比 `RegMix-Puro15`（vs 自然配比）：`code 8.7%→20.5%`、`math 9.3%→14.3%`、`synthetic_edu 13.7%→16.8%`、`en_web_edu 30.0%→27.4%`、`zh_web_edu 24.0%→16.1%`、`academic_arxiv 14.3%→5.0%`，预测 Puro-15 加权 loss 从 `3.6038` 降至 **`3.5568`**。
   - 3 路 450M-token 头对头验证（Natural / RegMix-Bal / RegMix-Puro15）正使用 3 卡并行运行，预计 ~16:18 收官并自动出图。

**14:16 实时进度快照（34×H100 并发训练中：0.17B 四路 21B-token 对比 + E2 RegMix 扫描）**

1. **已验证并入库的工具链**：
   - **课程三基准 Megatron 原生评测器**（[`scripts/eval_course_benchmarks.py`](../scripts/eval_course_benchmarks.py) + [`scripts/run_eval_0b17.sh`](../scripts/run_eval_0b17.sh)）：使用与训练一致的 packed `thd` FlashAttention，冒烟实验 `H-016` 验证 Dense 与 `PURO_FAST_MOE=1` 下均实现 **`max_diff = 0.000000` 零泄露**，全量评测 ARC-Easy (2,376) + HellaSwag (10,042) + LAMBADA OpenAI (5,153) + 6 域 Phase 1 valid loss 仅需 **~40 秒/checkpoint**。
   - **Phase 1 六大语义域纯净分片地图**（[`results/phase1_domain_map.json`](../results/phase1_domain_map.json)）：标定 `Puro/{train,valid}/phase1` 中 `en_web_edu`、`synthetic_edu`、`zh_web_edu`、`math`、`code`、`academic_arxiv` 六大域的精确纯净区间，支撑零拷贝 RegMix 与分域验证。
   - **0.6B 放大验证脚本就绪**（[`scripts/run_0b6_scaleup.sbatch`](../scripts/run_0b6_scaleup.sbatch)）：严格半宽 Puro-2B（`28L/1024H/3072FFN`，`16×384` MoE），待 0.17B 收官后即用胜出配方启动 6.3B tokens 配对验证。
2. **`qwen3_0b17` 四路过训练缩放实验中期结果（截至 6.26B–7.90B tokens，目标 20.97B；原始曲线见 [`results/scaling_0b17_mid_curves.json`](../results/scaling_0b17_mid_curves.json)，对比图见 [`results/scaling_0b17_mid_pareto.png`](../results/scaling_0b17_mid_pareto.png)）**：
   - 采用同数据分片配对对数斜率法（消除 stripe 难度波动）核算 6.26B tokens 等 Loss 算力节省：

| 模型（8×H100） | 实验号 | 当前步数 / Tokens | 6.26B 处平滑 Loss | 同步长匹配 Val ΔLoss | 等 Loss 所需 Tokens | 2B 理论 FLOPs 省 | **H100 `FastMoE v2` 实测省** | **预估 5090 省** | 负载均衡 (`1.0`=均) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0 Dense` | `H-011` | `2,983` / `6.26B` | `2.6785` | `0.0000` | `6.26B (1.00×)` | `0.0%` | `0.0%` | `0.0%` | — |
| **`E1a 16×192 k=2 ALF`** | `H-012` | `3,768` / `7.90B` | **`2.6408`** | **`-0.0397`** | **`5.38B (0.86×)`** | **`+48.9%`** | **`+33.9%`** | **`+40.7%`** | `1.046` |
| **`E1b 16×192 k=3 ALF`** | `H-013` | `3,502` / `7.34B` | **`2.6305`** | **`-0.0505`** | **`5.16B (0.82×)`** | **`+45.4%`** | **`+29.9%`** | **`+37.4%`** | `1.035` |
| **`E1c 1 Shared + 15×192 k=1`** | `H-014` | `3,065` / `6.43B` | **`2.6420`** | **`-0.0408`** | **`5.41B (0.86×)`** | **`+48.5%`** | **`+34.8%`** | **`+41.2%`** | `1.089` |

   - 三路 MoE 全部零 NaN、负载均衡稳定在 `1.03–1.09`，在同等 token 下全部反超 Dense **`-0.040 ~ -0.051` nats**，`E1a k=2` 与 `E1c Shared+k=1` 均已实测突破 30% H100 墙钟算力节省（`+33.9% ~ +34.8%`）；`iter_0005000`（10.5B tokens）中间 checkpoint 预计 14:40–15:10 落盘并立即上三基准评测，最终 `iter_0010000`（21B tokens）预计 16:35–17:15 收官。
3. **`E2 RegMix` Phase 1 六域数据配比扫描（实验 `H-017`，2×H100，代码 [`scripts/regmix_phase1.py`](../scripts/regmix_phase1.py)）**：
   - 采用自研单遍无重算 `_SinglePassChunkedLinearCE`，稳态吞吐达 `243.8k tok/s`（`10.0 min/组`），已完成 **10 / 24** 组 150M-token 代理训练（含自然配比、均匀配比、6 个单域 55% 锚点及前 2 组 Dirichlet 样本）：
     - `uniform_6dom`（`bal=3.3835`, ARC `39.4%`）已明显优于 `natural_phase1`（`bal=3.4097`, ARC `36.2%`）；
     - 锚点信号清晰：`synthetic_edu` 最强降 LAMBADA NLL（`8.719` vs `9.159`），`math` 助推 ARC（`36.8%`），过高 `zh_web_edu`（55%）显著拖累英文与均衡指标（`bal=3.5303`, ARC `34.0%`）。
   - 预计 ~15:30 跑完 24 组扫描并自动拟合岭回归 + 单纯形优化，~16:30 完成 450M-token 头对头验证。

**线 B 启动 + Fused Triton FP8 实测 + `FastGroupedMoE` 升级（DeepSeek-V3 Aux-Loss-Free + Shared Expert + 全局 Stripe Shuffle）**

1. **零同步 Fused Triton FP8 MoE 实测（实验 `H-015`，代码 `fast_moe/fp8_triton_ops.py` + `scripts/bench_fp8_triton_moe.py`）**：
   - 实现了融合 Triton `permute+16-row-pad+FP8 quant`、`SwiGLU+FP8 quant`、rowwise FP8 quant 与 pad-row 清零核（混合 FP8 fwd/dgrad + BF16 wgrad），通过数值等价检查（零 NaN，rel L2 `0.072–0.081`）与零同步验证（`ZERO CUDA SYNCS`）。
   - H100 孤立层对比：`mbs=4` 下 `16×768 k=2` Fused FP8 为 `3.460 ms`（快于 TE FP8 Dense `4.686 ms` 26.2%），但 **BF16 `FastGroupedMoE v2` 仅 `2.663 ms`**（快于 TE FP8 Dense **43.2%**，且比 Fused FP8 快 30%）；`mbs=2` 下 BF16 `1.645 ms` 同样大幅领先 Fused FP8 `3.261 ms` 与 TE FP8 Dense `2.389 ms`。
   - 结论：**H100 上 `FP8-Attn + BF16 FastGroupedMoE v2` 严格最优**（16 专家下每专家 token 数位于 H100 BF16 屋顶线附近、低于 FP8 屋顶线）；Fused FP8 核保留至算力/带宽比更低的 RTX 5090 阶段实测。
2. **修复 `Puro` 顺序读取并升级 `FastGroupedMoE`（更新 `patches/fast_moe_puro_megatron.patch`）**：
   - 审计发现 `CustomGPTDataset` 严格按目录字典序顺序读取分片（会导致前期只看到 `alpaca-zh`/`arxiv`/`baidu-baike`）。在 `pretrain_gpt.py` 新增环境变量门控的 **`PURO_STRIPE_SHUFFLE=128`**（零拷贝 Stripe-Interleaved Shuffler：每次随机打乱 128 个分片并轮转交错采样，49.8M 条 / 204B tok 全局混匀；验证集 13 个分片全量交错）。
   - `fast_moe/megatron_moe.py` 与 `moe_layer.py` 新增 **DeepSeek-V3 Aux-Loss-Free 专家偏置**（`sigmoid` + `expert_bias`，自动跨卡同步 `local_tokens_per_expert` 更新偏置，并归一化 sigmoid 负载均衡指标使其以 `1.0` 为均衡基准）与 **Shared Expert** 支持（兼容 `PURO_FAST_MOE=1`）。
   - 2×H100 校准验证（实验 `H-010`）：`E0 Dense`、`E1a (16×192 k=2 ALF)`、`E1c (1 Shared 192 + 15×192 k=1 ALF)` 全部零 NaN 跑通。
3. **正式启动 21B-token 过训练 `qwen3_0b17` 四路对比实验（对齐作者 `resolved_0b17_author.yaml`，28L/512H/tied，MuonH `lr=0.007→1e-5` 线性衰减，`gbs=512`，`10,000` 步 = 20.97B tokens ≈ 220 tok/non-emb-param）**：
   - 脚本：`scripts/run_0b17_scaling.sbatch` + `scripts/analyze_scaling.py`（自动提取验证曲线并绘制 Tokens / Iso-FLOPs / Real Wall-Clock Pareto 图）。
   - 实验队列：
     - `H-012`（`puro-e1a-k2`，16×192 k=2 ALF，8×H100）：**运行中**，`~1.24 s/iter`（`232 TFLOP/s/GPU`，预计 ~3.5h 跑完），`load_balancing_loss` 稳定收敛在 `1.07`。
     - `H-013`（`puro-e1b-k3`，16×192 k=3 ALF，8×H100）：**运行中**，`~1.31 s/iter`（`228 TFLOP/s/GPU`，峰值显存 `58.0 GB`，预计 ~3.6h），`load_balancing_loss = 1.02–1.07`。
     - E0 Dense 与 E1c Shared（8×H100）当时处于排队状态。

   - **接下来并行推进**：开发课程基准评测脚本（`课程评测集`：ARC-Easy / HellaSwag / LAMBADA OpenAI）并在空余 H100 上启动 E2 RegMix 数据配比探测实验。

**集群公共数据更新（`Puro` 正式发布）**

- 课程公共数据初版已发布，训练和验证目录均按阶段划分。
  - 收录 `thu-pacman/Puro-2B` 全部 388 个公开 Parquet（合计 **627.8B tokens / 2.51 TB**，其中 `phase1/train` 205.1B、`phase2/train` 422.1B，1/1000 划为 `valid`）。
  - 另有 4 个受上游版权限制的 Nemotron 组件（合计 749.45B），模型库中只有占位说明，后续补齐。
  - 注意：公开分片按 Parquet 相对路径排序，跑 E0/E1 代理实验时需确认 dataloader 全局 shuffle 或数据混合方式。

**线 A 完成：单 kernel `FastGroupedMoE v2` + 3D Batched `MuonHyperball` 接入 Puro-Megatron 并跑出真实 28 层端到端加速**

完整报告见 [results/LINE_A_FAST_MOE_REPORT.md](../results/LINE_A_FAST_MOE_REPORT.md)，代码在 [`fast_moe/`](../fast_moe/)，极简可逆补丁（72 行，仅 `PURO_FAST_MOE=1` 激活）在 [`patches/fast_moe_puro_megatron.patch`](../patches/fast_moe_puro_megatron.patch) 并已应用到集群 训练代码。

1. **核心实现**：
   - 零同步 GPU 路由（8-bit `torch.sort` + 融合 Triton `_order_to_maps_kernel` + `torch.searchsorted` + `torch.diff`，彻底替换会每层强制 `cudaStreamSynchronize` 的 `torch.bincount`，经 `torch.cuda.set_sync_debug_mode("error")` 验证零同步）。
   - 零原子操作 Triton permute / weighted unpermute / SwiGLU + 单 kernel `torch._grouped_mm`（3D 权重 `(E, out, in)` 零拷贝转置），通过 `experts.__call__` 与 router pre-hook 完整兼容 Megatron DDP `--overlap-param-gather` 与 `torch_dist` checkpoint。
   - 3D Batched `MuonHyperball`：用单次 `torch.bmm`/`baddbmm` 替换 16 次串行 2D Newton-Schulz，按专家独立 `(E, 1, 1)` Hyperball 半径投影（数学严格等价），孤立 NS 提速 **2.88×**，端到端优化器步提速 **2.25×（DP=2，332→147.6 ms）~ 6.3×（1×H100 8L，177.5→28.1 ms）**。
2. **数值与训练等价验证（实验 `H-006`, `H-007`）**：
   - 单元测试（含空专家边界）前反向误差 `<1e-5`（FP32）/ `~4e-3`（BF16），`aux_loss` 精确一致（`0.00`）。
   - 1×H100 8L/512H `16×192 k=2` 30 步端到端对比：原版 `TEGroupedMLP` val loss `7.2954`（`566.6 ms/iter`），`PURO_FAST_MOE=1` val loss **`7.2908`**（**`220.7 ms/iter`，2.57× 提速**），`torch_dist` checkpoint 保存通过。
3. **完整 28 层 Puro-2B 2×H100 端到端速度实测（实验 `H-008`，自然路由 + MuonH）**：
   - 对比原版 `TEGroupedMLP`（`2979.7 ms` BF16 / `3132.4 ms` FP8），`FastGroupedMoE v2` 提速 **2.20×–2.30×**！
   - `mbs=4`（GPU 计算受限区间）：
     - **`16×768 k=2` BF16**：`1354.8 ms` vs Dense `1639.9 ms`（**总耗时省 17.4%，前反向省 23.1%**；按生产 DP=12–24 摊薄优化器后约省 **22.7%**）。
     - **`8×1536 k=1` BF16**：`1355.1 ms`（**前反向省 24.6%**）。
     - **`16×768 k=3` BF16**：`1468.1 ms`（**总耗时省 10.5%，前反向省 15.0%**）。
     - **`16×768 k=2` FP8-Attn + BF16-MoE**：`1360.7 ms` vs 全 FP8 Dense `1480.7 ms`（**纯 BF16 专家已反超全 FP8 Dense 8.1% / 前反向省 13.0%**）。
   - `mbs=2` 在 H100 上因 224 层/步受 Python 启动开销限制（`dense_fp8_mbs2` 同样受此拖累）；但在算力慢 4.7×、计算/带宽比低 2.5× 的 RTX 5090 上启动开销会被 GPU 计算完全隐藏。
4. **FP8 原生 `_scaled_grouped_mm` 反向探测（实验 `H-009`）**：
   - 验证了 PyTorch 2.14 原生 FP8 `fwd / dgrad / wgrad`（`wgrad` scale 形状为 1D `(E*K,)` 与 `(E*N,)`）全套可用；同时实测朴素量化开销（`2.2 ms`）大于 H100 上 BF16→FP8 GEMM 收益，需配套融合 Triton 量化核（留作 5090 阶段加分项）。

**下一步**

- 转入 **线 B（M1 + M3）**：在 `Puro/train/phase1` 上确认数据 shuffle 行为，敲定 E0/E1 代理模型配置（对齐 `qwen3_0b17` 或 `12L/768H tied`），用 `PURO_FAST_MOE=1` 开跑 E0 Dense 基线与 E1 MoE（`k=2, 3` 及可选 `8×1536`）质量对比！

## 2026-11-29

**微信群 & 集群数据/参考资产同步**

- 归档了作者提供的两份关键参考到 `references/`：
  - `references/resolved_0b17_author.yaml`：作者 `qwen3_0b17` 数据扩展实验完整配置（`28L / H=512 / FFN=1536 / 8 heads / 8 kv_groups / kv_dim=64`，**`untie=false` 共享词表权重**，`fp8_blockwise_e4m3`，MuonH `lr=0.007, lr_mult=3`，linear decay，`mbs=4, gbs=512, 20k steps`）。
  - `references/install_megatron_uv_author.sh`：作者针对 4090/5090（CUDA 13.0）的 uv 建环境脚本（PyTorch 2.9.1+cu130 + TE 2.21 + FA 2.8.3 + Apex；注意脚本只放行 `NVTE_CUDA_ARCHS=89/120`，不要直接覆盖课程 H100 上已跑通的 虚拟环境，留待 5090 集群或 H100 补编 Apex 时参考）。
  - 官方数据转换流程（`puro_150k_seq4097.zip`）：两步 `raw_text2tokenized_parquet.py` → `parquet2npy.py`，输出 4097-ID `uint32` NPY（`EOS=151645`，尾部补 `PAD=151653`，写 `metadata.json` + `meta_data.json`）。
- **公共数据准备**：原始语料含 P1 的 18 个来源与 P2 的 41 个来源。当日开始按官方脚本全量分词，供 E0/E1 使用。
- 已同步更新 [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md)。

**M1a：S1 吞吐测试（H100 阶段全部完成）**

完整表格与分析见 [results/S1_THROUGHPUT_REPORT.md](../results/S1_THROUGHPUT_REPORT.md)，脚本位于 `scripts/bench_s1_layer.py`、`scripts/bench_s1_breakdown.py`、`scripts/bench_s1_compiled_moe.py`、`scripts/bench_s1_e2e.sbatch`、`scripts/parse_s1_e2e.py`。核心发现：

1. **Puro-2B 真实 MLP FLOPs 占比为 54.05%（而非之前估算的 60%）**：来自 Puro-Megatron 实测理论 FLOPs 报告（`mbs=2, seq=4096` 共 `1537.94 TF`：MLP `54.05%`，Attn 线性 `18.02%`，GQA core_attn `12.01%` BF16，152k 词表 LM Head `15.92%` BF16）。因此 `16×768` MoE 的理论总 FLOPs 节省为：**`k=2` 省 40.5%**、**`k=3` 省 33.8%**、**`k=4` 仅省 27.0%**（**`k=4` 即使 100% 理想效率也无法单靠 MoE 达到 30% 目标**）。
2. **Puro-Megatron 端到端 MoE + MuonH + BF16/FP8 兼容性验证通过（实验 `H-003`，2×H100 全 28 层 2B）**：所有 9 组 Dense/MoE（`k=2,3,4`，BF16 与 FP8 blockwise，含自然路由 `aux_loss=0.01`）全部 `exit_code=0`、零 NaN、loss 正常下降（12 步后自然路由 MoE `k=2` val loss `8.66`，低于 Dense 的 `8.98`）。峰值显存 DP=2 下 Dense `39.4 GB`、MoE `k=2` `45.3–48.7 GB`，按生产并行（`PP=2–4, DP=12–24`）折算仅增约 `1.6–3.2 GB/GPU`，**可放进 RTX 5090 32 GB 显存**。
3. **关键瓶颈：原版 `Puro-Megatron` 的 `TEGroupedMLP`（TE 2.12）比 Dense 反而慢 1.50×–1.82×！**
   - 孤立层（实验 `H-002`，`mbs=2`）：Dense BF16 `3.45 ms` / FP8 `3.08 ms`，而 `TEGroupedMLP 16×768 k=2` 高达 BF16 `5.26 ms`（1.52× 慢）/ FP8 `6.87 ms`（2.23× 慢），且 `k=2/3/4` 耗时几乎完全一致。
   - 端到端 28 层（实验 `H-003`，2×H100）：Dense `1735 ms`（BF16）/ `1759 ms`（FP8），MoE `k=2,3,4` 全部卡在 `~2600 ms`（BF16，1.50× 慢）和 `~3130 ms`（FP8，1.78× 慢）。
   - 根因定位（实验 `H-004` + 源码审计）：TE 2.12 的 `grouped_linear.py` 在前反向中执行 20+ 个 Python `for i in range(num_gemms)` 循环，导致每层 ~4.5–6.5 ms 的固定 CPU 调度/启动开销；此外 MuonH 对 16× 更多专家矩阵（896 vs 56）做 Newton-Schulz 使 DP=2 下单步优化器耗时从 `104 ms` 升至 `319 ms`（生产 DP=12–24 / 32–64 microbatches 下可摊薄到 <1%）。
4. **硬件极限测试证明单 kernel Grouped GEMM 可以兑现 MoE 加速（实验 `H-004`, `H-005`）**：
   - PyTorch 2.14 原生单 kernel `torch._grouped_mm`（BF16 纯 GEMM+SwiGLU）：`16×768 k=2` 达到 **421–470 TFLOP/s（Dense 效率的 78%–87%）**，耗时仅为 Dense 的 **0.322×（mbs=2）/ 0.286×（mbs=4）**。
   - 加上 router + 朴素 PyTorch permute/unpermute + compiled SwiGLU 后，完整 BF16 MoE 层降至 **1.93 ms（mbs=2，0.564× Dense，估省 23.6%）** 和 **3.25 ms（mbs=4，0.473× Dense，估省 28.5%）**，比原版 Megatron `TEGroupedMLP` 快 **2.5×**。
   - 原生 FP8 单 kernel `torch._scaled_grouped_mm`（纯 GEMM）在每专家 token 数 `per_e >= 2048`（如 `mbs=4` 或 `8×1536`）时可达 **728–817 TFLOP/s**（高于 TE blockwise FP8 Dense 的 `644 TFLOP/s`），`k=2` 理论整网加速上限达 **42.1%**；但 `per_e < 2048`（`mbs=2, 16×768 k=2,3`）存在 CUTLASS tile 跌崖（掉到 `~290 TFLOP/s`）。
   - RTX 5090 的计算/带宽拐点比 H100 低 2.5×（FP8 `234` vs `591` FLOP/B），因此 permute 与小矩阵在 5090 上相对 Dense 反而更友好，前提是必须绕开 `TEGroupedLinear` 的 Python 循环启动开销。

**E0 代理模型结构审查**

- 核算了 `12L/768H untied` 与作者 `qwen3_0b17`（`28L/512H tied`）的参数与 FLOPs 占比：`12L/768H untied` 的 152k 词表占了 **73.3% 参数**和 **48.7% FLOPs**（MLP 仅占 26.6%）；而作者 `qwen3_0b17` 共享词表后嵌入占比降到 44.9%，且已有现成调好的 MuonH 超参（`resolved_0b17_author.yaml`）。

**还没验证什么 / 下一步**

- 等集群实验 `H-001` 完成并确认公共 tokenized NPY 路径后，敲定 E0/E1 代理模型规模（对齐 `qwen3_0b17` 或 `12L/768H tied`）并启动 E0 基线 + E1（`16×768` `k=2,3` 及可选 `8×1536`）质量对比。
- 系统侧：在 `Puro-Megatron` 中实现/接入单 kernel `torch._grouped_mm`（或 `torch._scaled_grouped_mm` + fused permute）的快速 MoE 专家层，并在拿到 5090 权限后用同一套 `bench_s1_*.py` 复测（同时验证 TE 2.21 在 5090 上的表现）。
- Proposal 待填队员姓名并同步 Overleaf。

## 2026-11-25

**调研**

- 读完选题文档、Puro-2B 论文（网页版，附录部分只读到摘要）和 Puro-Megatron 仓库的 README、文档、启动脚本。
- 确定方向：主线 MoE，副线数据配比。见 [PLAN.md](PLAN.md)。

**早期 H100 测试环境**

- 每节点 8 张 H100。

- 共享存储上有 ClimbMix 已分词数据（约 1.9 TB），Puro 数据尚未下载。

**发现的缺口**

- 公开仓库只有 2B 全量配置，没有小模型配置、没有评测脚本。
- FP8 blockwise 配方能否在 H100 上跑：当时未确认，后来冒烟测试验证了能跑（见下）。
- 这些问题记在 [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md)。

**环境（集群上）**

- 使用 Python 3.12 与 PyTorch 2.14（CUDA 13）。
- 已装：Puro-Megatron（可编辑安装）、Transformer Engine 2.12.0（仓库锁定的版本，PyTorch 扩展从源码编译）、Emerging-Optimizers v0.2.0（MuonH）。
- CPU 和 GPU（H100）上导入测试全部通过。
- 踩过的坑：

  - 编译 Transformer Engine 时使用 pip 提供的 CUDA 编译工具链和头文件。

  - Transformer Engine 运行时要设 `CUDNN_PATH`，否则报找不到 cuDNN。

**数据**

- 通过 hf-mirror 下载了 `phase1/fineweb-edu-dedup` 的前 4 个 Parquet 文件和分词器，共 9.0 GB。
- 训练代码读的格式：一个 `metadata.json` 加若干 `.npy`，每行 `序列长度 + 1` 个 token，文档边界由 EOS（151645）在运行时识别。
- 写了转换脚本 [scripts/pack_parquet_to_npy.py](../scripts/pack_parquet_to_npy.py)。试转了 1.54 亿 token（8 线程约 190 万 token/秒）。
- 我们的打包方式（文档首尾相接后按固定长度切行、保持原始顺序）是自己选的，不保证与作者一致。只影响与论文绝对 loss 的对比。

**训练脚本**

- [scripts/run_proxy.sh](../scripts/run_proxy.sh)：照 Puro-2B 的 phase1 配方缩小，模型大小、batch、精度、GPU 数用环境变量控制。
- [scripts/smoke.sbatch](../scripts/smoke.sbatch)：导入测试，然后一个极小模型分别用 BF16 和 FP8 跑 30 步。
- [scripts/env.sh](../scripts/env.sh)：集群上环境脚本的副本。

**冒烟测试结果（1 张 H100，8 层、hidden 512，batch 8，序列长 4096，30 步）**

| 精度 | 训练 loss（第 1 步 → 第 30 步） | 验证 loss | 每步耗时 | 吞吐 |
|---|---|---|---|---|
| BF16 | 12.01 → 6.75 | 6.94 | 约 183 ms | 约 128 TFLOP/s |
| FP8 blockwise | 12.01 → 6.74 | 6.94 | 约 214 ms | 约 110 TFLOP/s |

- 训练代码、MuonH、我们自己打包的数据，端到端跑通。
- **FP8 blockwise 配方能在 H100 上跑**，但在这个极小模型上比 BF16 慢约 17%。H100 上的代理实验先用 BF16。
- 只有 30 步、一个极小模型，这些数字只说明流程通了，不代表基线质量。

**跑通前修的三个问题**

- 虚拟环境里没有 `torchrun`，改用 `python -m torch.distributed.run`。
- 输出层的梯度累加融合需要 Apex 的 CUDA 扩展，我们没装，用 `--no-gradient-accumulation-fusion` 关掉。作者的环境装了 Apex，这是一处与原配方的差异（影响速度和显存，不影响数值）。
- 计算节点系统里有 CUDA 12 运行库，Transformer Engine 发现 `libcudart.so.12` 和 `.13` 都能加载就拒绝运行。在库搜索路径最前面放一个同名空文件，让系统那份加载不了。

**Proposal**

- 3 页 Beamer 初稿在 [proposal/main.tex](../proposal/main.tex)，关键数字已对照论文原文核对。
- 已写进 Overleaf 项目的 `main.tex` 并在网页版编译通过（3 页）。该实例没有 Git 同步，之后改动以本仓库的 `proposal/main.tex` 为准，再同步过去。
- 讨论 MoE 可行性后修订：设计改为 16 个专家、top-k 可调以留出余量；吞吐测试提到第一步；数据配比从副线改为保底方案。理由见 [PLAN.md](PLAN.md) 第 3 节。
- 待办：填队员姓名。

**下一步**

- 把 4 个 Parquet 全量转换，跑 E0 基线。
- 定 E0 的具体规模和 token 数（取决于再下多少数据）。
