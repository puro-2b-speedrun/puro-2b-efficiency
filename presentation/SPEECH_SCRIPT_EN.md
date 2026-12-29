# Puro-2B Compute Efficiency — 10-Minute 3-Speaker Script (English)

> **Synced with**: `presentation/slides.pdf` (15 slides, 16:9)  
> **Target Pacing**: **7 min 30 sec – 8 min 00 sec** spoken aloud (~1,080 spoken words at ~140 WPM, comfortably inside the 10-minute presentation limit with buffer for speaker handoffs and 2 minutes of Q&A)  
> **Suggested 3-Part Split (flexible — assign speakers as you prefer)**:
> - **Part A (Slides 1–6, ~3:00)**: Motivation, H100 cumulative compute savings, `FastGroupedMoE`, 3D `MuonHyperball` bugfix, signal scaling, and `Puro-Next`
> - **Part B (Slides 7–12, ~3:05)**: Phase-1/Phase-2 data curriculum, Official Puro-15 evaluation breakdown, 17B-to-1.4T scaling checks, cross-node 32 GB co-design, and controlled negative results
> - **Part C (Slides 13–15, ~1:35)**: Real 16× RTX 5090 deployment (aligned to Paper P1 + why BF16 LM Head), combined projected compute savings, and summary (all 3 stand together for Q&A)
>
> **Delivery Tips (per `docs/REQUIREMENTS_AND_RUBRIC.md`)**:
> 1. For every main chart, briefly state **the x-axis, y-axis, and what the bars/curves represent** before giving the headline takeaway.
> 2. Keep handoffs crisp (one short sentence).
> 3. On Slide 15, **all three members stand together at the front** for Q&A (and remember to fill in each member's specific role on Slide 15 once you finalize your division).

---

## Part A: Motivation, Overall Roadmap & Architecture (Slides 1–6, ~3:00)

### Slide 1 — Title (0:00 – 0:15, ~15s)
Hello everyone. Today we're presenting our work on **Improving the Compute Efficiency of Puro-2B**. Using the locked 1.4-trillion-token corpus with zero external data, we co-designed MoE kernels, data curricula, and 32 GB multi-node training. On H100, our full recipe cuts compute by **42% to 46%** while outperforming Dense across all 15 official benchmarks (**35.64% vs 35.28%**). At the end, we'll also share our real 16× RTX 5090 deployment results.

### Slide 2 — Motivation: Where Puro-2B Spends Compute (0:15 – 0:45, ~30s)
Let's start with why we picked these three levers.
- On the **left**, we break down per-token FLOPs for Puro-2B. At 700 tokens per parameter, the model is heavily capacity-limited, yet it still spends **54.1%** of its compute inside dense SwiGLU MLPs. Replacing dense FFNs with sparse MoE both lowers FLOPs and doubles capacity.
- On the **right**, we split the paper's 22.5k GPU-hours across its two training stages: **Phase 1 (P1, 439B tokens, 24 GPUs)** is broad general pretraining, while **Phase 2 (P2, 960B tokens, 73% of GPU-hours)** is a quality-sorted curriculum stage. Auditing the official shards revealed two more levers: P1 puts **49.2%** of its tokens into low-yield web and synthetic text versus only **14.1%** Math and Code, and P2 is strictly sorted from lower to higher quality.

### Slide 3 — Our Approach: Cumulative Compute Reduction on H100 (0:45 – 1:15, ~30s)
This stacked bar chart shows how our three levers accumulate step by step on H100. The x-axis shows cumulative compute relative to the 1.40T Dense baseline; blue is Phase 1, green is Phase 2, and the red dashed line marks the 70% (-30%) target:
1. Official Dense sits at `31% + 69% = 100%`.
2. Adding single-kernel `FastGroupedMoE (k=3)` speeds up both phases by **10.6%**, bringing total compute to **89%**.
3. Adding Phase-1 `RegMix` trims only the blue Phase-1 bar by **15%**, dropping the total to **85%**.
4. Finally, adding Phase-2 `Tail-55%` trims the green Phase-2 bar by **45%**, bringing combined H100 compute down to **58%**—a **42% reduction** (or **46%** with `k=2`)—while beating Dense on True-2B proxies (**35.64% vs 35.28%**).

### Slide 4 — Single-Kernel `FastGroupedMoE` & 3D `MuonHyperball` (1:15 – 1:50, ~35s)
First, how did we make MoE actually faster and converge cleanly? We replaced each width-6144 dense MLP with 16 fine-grained width-768 experts (2× total capacity, activating `k=2` or `k=3`).
- On the **right**, we show single-layer H100 wall-clock time in milliseconds. Stock Megatron `TEGroupedMLP` loops over experts in Python, making FP8 MoE **6.87 ms**—**2.23× slower** than FP8 Dense (**3.08 ms**). By packing experts into a contiguous 3D tensor with fused Triton routing and a single zero-sync `torch._grouped_mm`, we cut layer latency **56%** to **1.36 ms**, delivering **10.6% to 16.0%** end-to-end H100 speedups.
- On the **bottom left**, we extended `MuonHyperball` to batched 3D experts: each of the 16 experts is projected onto its own hypersphere with separate `gate` and `up` orthogonalization (keeping all 16 radii tightly balanced at **1.0025×**), and expert learning rates are scaled by **0.35** ($1/\sqrt{E/k}$) to match their smaller per-expert batch size.

### Slide 5 — Restoring Expert Signal Scale Under `MuonHyperball` (1:50 – 2:20, ~30s)
Even with balanced spheres, fine-grained MoE still lagged early in training. The intuition is straightforward: splitting one dense FFN into 16 small experts shrinks output magnitude by **4×**, and unlike AdamW, `MuonHyperball` pins every expert's norm on a fixed sphere so weights cannot grow back on their own. Here, **`scale`** is simply a constant multiplier applied to the normalized router weights—just like DeepSeek-V3's routed scaling factor. Raising `scale` from `1.0` to **`2.5`** amplifies each selected expert's output by 2.5× and restores signal strength at zero extra compute.
- On the **left** (0.35B validation loss vs steps), `scale=2.5` (green) removes **80.7%** of the early gap compared to `scale=1.0` (red).
- On the **right**, transferred zero-shot to True-2B (10.5B tokens), `MoE k=3` beats Dense on all **19 out of 19** validation checkpoints and wins by **+0.56 pp** across the 15 benchmarks (**35.10% vs 34.53%**, with HumanEval **+5.49 pp**).

### Slide 6 — Architecture Extensions: `Puro-Next` & 25% Loss-Guided `MTP-1` (2:25 – 3:00, ~35s)
Beyond core MoE, we evaluated four architecture extensions—what we call `Puro-Next`. The **left** chart shows 0.6B Official Puro-15 scores as we test each module; all four win with **98.8%** linear additivity:
1. **`Block AttnRes` (+0.21 pp)** replaces fixed residual sums with learned attention weights over prior layer blocks, accelerated **3.3×** by our fused Triton v2.1 kernel.
2. **`Compact Engram` (+0.49 pp)** adds lightweight token n-gram lookup tables in layers 2 and 14 to offload static knowledge from the FFN.
3. **`Shared+k2` (+0.70 pp)** pairs one always-on shared expert with two routed experts at the same compute as `k=3`.
4. **`MTP-1` (+0.85 pp) and our 25% Loss-Guided Mix-MTP**: Multi-Token Prediction adds a training-only head predicting token `t+2` at zero inference cost. As the **right** chart shows (cross-node 2B step time and VRAM), full 100% MTP takes **3.62 seconds** and OOMs at **32.8 GB**. By keeping full sequence context through the MTP layer and running the expensive 152k vocabulary head only on the **12.5% hardest + 12.5% random** tokens, we cut MTP overhead by **49%**, fit under 32 GB (**31.2 GB**), and beat uniform random sampling on all 6 metrics.

> *[Handoff: Part A → Part B]*  
> Next, my teammate will walk through our data curriculum, full 15-benchmark evaluations, scaling checks, and cross-node 32 GB co-design.

---

## Part B: Data, Evaluation, Scaling & Cross-Node Co-Design (Slides 7–12, ~3:05)

### Slide 7 — Phase-1 Data: 10-Domain Nemotron `RegMix-Puro15` (3:00 – 3:30, ~30s)
Moving to data—again with zero external tokens. Across 10 Phase-1 domains, we ran 32 proxy mixtures and fit a regression model ($R^2 = 0.82$) to optimize the mix.
- On the **left** (blue = natural mix, green = `RegMix-Puro15`), we cut noisy Nemotron web and synthetic text in half (**49% to 25%**) and lift Math and Code **2.5×** (**14% to 35%**). This saves **15%** iso-loss tokens at 450M and adds **+0.59 pp** at 0.6B.
- On the **right**, auditing all 439B Phase-1 tokens confirms repetition stays well below the **4.0×** degradation threshold—even Code peaks at just **2.44×** epochs.

### Slide 8 — Phase-2 Curriculum: `Tail-55%` & Frozen-Router Soup (3:30 – 4:00, ~30s)
Next is Phase 2, which accounts for 73% of total compute.
- On the **left**, sampling 10% of the official Phase-2 shards shows Math share climbing monotonically from **19.9% to 27.9%** across the 960B stream. So with **`Tail-55%`**, we skip the lower-density first 45% and train only on the high-quality tail.
- On the **right**, we compare True-2B two-stage proxy scores across the 15 benchmarks. Cutting **45%** of Phase-2 compute, **`MoE Tail-55%`** hits **35.64%**—beating full 100% Dense (**35.28%**) by **+0.36 pp**—and **`MoE Unif-65%`** reaches **35.57%**. Notice that `Dense Tail-55%` drops to **34.97%**, showing MoE's extra capacity is key to cutting Phase 2 cleanly. Finally, freezing router weights during Phase-3 checkpoint souping beats uniform averaging in both paired trials.

### Slide 9 — Official Puro-15 Evaluation: True-2B Breakdown (4:00 – 4:35, ~35s)
Here is the detailed breakdown across all 15 official benchmarks—**64,464 questions** in total.
- The **left** chart summarizes all five True-2B configurations from Phase 1 through two-stage training, where both `MoE Unif-65%` (**35.57%**) and `MoE Tail-55%` (**35.64%**) surpass 100% Dense (**35.28%**).
- The **right** chart shows key per-task deltas for `MoE Tail-55%` minus `Dense 100%`. Overall gains come strongly from reasoning and coding—BoolQ **+8.90**, ARC-Easy **+3.45**, ARC-Challenge **+2.05**, HumanEval **+1.22**, and RK-11 **+0.96 pp**. Honestly reporting the trade-off: skipping the Phase-2 prefix slightly lowers elementary arithmetic (GSM8K **-3.03**, MATH-500 **-2.20**), which `Unif-65%` preserves. Also at the bottom, unannealed `Puro-Next` True-2B at 5.6B tokens (**31.26%**) already passes fully annealed 2B Dense at 4.2B (**30.82%**).

### Slide 10 — Will 17B Results Hold at 1.4T? Overtraining & Scaling Check (4:35 – 5:10, ~35s)
A very fair question right after Slide 9 is: our True-2B proxy only covers about **1%** of 1.4T (**7 vs 700 tokens per parameter**)—will MoE's lead still hold at 1.4T? We ran two direct checks:
- On the **left**, we plot MoE's gain over Dense as we push overtraining up to **220 tokens per parameter**. Instead of shrinking, MoE's margin widens steadily from **+0.40 pp** to **+1.45 pp**, meaning the heavily overtrained 700-TPP regime actually favors MoE more.
- On the **right**, we fit a 4-scale scaling law (solid = MoE, dashed = Dense, log tokens vs annealed Phase-1 loss). Holding out all 2B data, the red diamonds blind-predict True-2B loss within **0.27%** error, giving us solid confidence in scaling transfer.

### Slide 11 — Cross-Node 32 GB Co-Design: `PP=4` Rebalancing (5:10 – 5:40, ~30s)
To prepare for 32 GB multi-node clusters, we benchmarked real two-node (`2N×2G`) scaling and caught a single-node profiling trap.
- On the **left** (cross-node step time in ms), `PP=2` looked 5.5% faster on a single NVLink node, but across two physical nodes it doubled per-GPU AllReduce traffic and ran **22.4% slower** at `GBS=64` (+5.3% even at `GBS=256`). Meanwhile, rebalanced `PP=4 k=2` (`8|8|8|4`) ran **9.5% faster** than Dense.
- On the **right** (worst-case `DP=1` peak allocated VRAM against the 32 GB red dashed line), official `9|9|9|1` OOMs with MoE at **36.8 GB**. Rebalancing layers off Stage 0 and Stage 3 (`7|8|8|5`) brings full-attention `k=3` down to **29.0 GB** at `DP=1` (~26 GB at 96-GPU `DP=24`).

### Slide 12 — Controlled Negative Results on H100 (5:40 – 6:05, ~25s)
Finally, two controlled negative experiments on H100 saved our production runs from two major pitfalls:
- On the **left** (2B gradient norm vs step), `TE FP8 LM Head` looked lossless for the first 1,000 steps, but after **step 1,250** logit sharpening caused a **5×** gradient blowup and a **-1.39 pp** drop; keeping the LM head in BF16 (green) restored stability immediately.
- On the **right** (delta Official Puro-15 across scales), `3:1 SWA + GQA 16:4` improved small proxies (+0.30 to +0.33 pp) but reversed to **-0.44 pp** on True-2B. Since rebalanced `PP=4` already fits full attention under 32 GB, we pruned SWA cleanly.

> *[Handoff: Part B → Part C]*  
> Next, our third teammate will present our real 16× RTX 5090 deployment results and wrap up.

---

## Part C: Real 16× RTX 5090 Deployment & Summary (Slides 13–15, ~1:35)

### Slide 13 — Real 16× RTX 5090: Opt Dense vs MoE & Why BF16 (6:05 – 6:50, ~45s)
Now let's look at real deployment on two nodes of **16× RTX 5090** (note that here `2N×8G` runs full `GBS=1536` with 96 microbatches per step, which amortizes `PP=2` communication unlike the small-batch 4-GPU setup on Slide 11).
- On the **right**, we compare throughput in tokens/s/GPU, with percentages aligned strictly against **Paper Phase 1 (`20.3k`, 24 GPUs)**. Keeping the official P1 `18|10` layout and adding 3-layer recompute for 16-GPU 32 GB VRAM, pinning FlashAttention-2 to stop a cuDNN memory leak, and adding BF16 AllReduce (with FP32 local accumulation), **`Opt Dense`** runs at **22.6k tok/s**—**+11.5%** over Paper P1 (**+31%** over the 24–96 GPU blended average, noting 16 vs 24 GPUs). After fixing SM120's `mbs=2` CPU-dispatch bottleneck, **`Safe MoE v2`** reaches **23.3k tok/s** (**+14.9%** over Paper P1).
- On the **left**, we plot only our **three genuinely measured curves on the same 16×5090 cluster** (validation loss vs GPU-hours). Blue **`Opt Dense`** has run continuously with zero NaNs up to **266.8B tokens** as of last night (231B shown on this plot), and green **`Safe MoE v2`** ran cleanly to **78.6B tokens** (0 NaN).
- Why BF16 LM Head instead of FP8? Look at the red **`MoE v1 (FP8)`** curve: even though FP8 LM Head pushed throughput to **28.9k (+42% vs P1)**, live training **diverged sharply at step 5,200** (+0.164 nats)—matching our H100 negative result. Switching to BF16 LM Head eliminated gradient spikes immediately.

### Slide 14 — Projected RTX 5090 Compute Savings: Speed + Data Reduction (6:50 – 7:20, ~30s)
Putting real 16×5090 throughput together with our H100-verified MoE data cuts gives this total GPU-hour outlook against the 22.5k paper baseline and the 15.8k (-30%) target line:
- Measured 16×5090 throughput alone at full 1.40T (with a +5% buffer) saves **20% to 22%** (blue bars: **18.0k** for Opt Dense, **17.5k** for Safe MoE v2).
- Pairing **`Safe MoE v2`** with our two H100-verified MoE winners from Slide 8—`RegMix` plus `Unif-65%` or `Tail-55%` (noting Dense needs milder P2 cuts)—projects **11.3k to 12.5k GPU-hours** (**-45% to -50%**). This explicitly assumes 16-GPU per-GPU throughput holds under multi-node Phase-2 scaling; our next steps are 48–96 GPU Phase-2 validation, fixing MoE's 12.5k checkpoint OOM, and final 15-benchmark evaluation against 57.81.

### Slide 15 — Summary, Contributions & AI Usage (7:20 – 7:40, ~20s)
> *[All three teammates stand together at the front]*

To summarize: on H100, `FastGroupedMoE` + `scale=2.5`, `Puro-Next` with 25% Mix-MTP, `RegMix` + `Tail-55%`, and rebalanced `PP=4` achieve **-42% compute** while beating Dense (**35.64% vs 35.28%**). On real 16× RTX 5090, Opt Dense and Safe MoE v2 deliver **+11.5% and +14.9%** throughput over Paper P1, projecting **-45% to -50%** combined savings with MoE data cuts.

For team contributions, the three of us—Changxun Pan, Junhao Huang, and Zhengyang Zhang—divided responsibilities across **[insert each member's specific focus before presenting]**. AI coding assistants helped draft boilerplate kernels, Slurm and plotting scripts, and LaTeX formatting, while all experimental designs, root-cause fixes, unit checks, cluster runs, and numbers were verified by our team. Thank you—we're happy to take any questions!

---

## 2-Minute Q&A Rapid-Fire Cheat Sheet (English)

1. **Q: Your True-2B evals only trained for 14–17B tokens (~1% of 1.4T). Why should the gains hold at 1.4T?**  
   **A**: Three checks on Slide 10: (1) overtraining small models up to `220 TPP` actually *widens* MoE's lead over Dense from `+0.40 pp` to `+1.45 pp`, so 700 TPP favors MoE even more; (2) a 4-scale scaling law fit *without* any 2B data blind-predicts True-2B loss within `0.27%`; (3) full-corpus 439B `RegMix` stays under `2.44×` epochs (`< 4.0×`). Plus our 15–20 pp budget cushion lets us relax Phase-2 truncation dynamically (e.g., to `Tail-70%`) if mid-run gates warrant it.

2. **Q: On Slide 9, `Tail-55%` drops 2–3 points on GSM8K and MATH-500 compared to Dense 100%. How do you handle that?**  
   **A**: That's a genuine trade-off from skipping the first 45% of Phase 2, which carries basic arithmetic scaffolding—we gain strongly on reasoning and code (`RK-11 +0.96 pp`, `HumanEval +1.22 pp`, overall `+0.36 pp`). Right beside it, `Unif-65%` keeps uniform Phase-2 coverage, brings GSM8K right back to `11.1%` (matching Dense `11.2%`), still beats Dense overall (`+0.29 pp`), and projects `-45%` compute savings.

3. **Q: Why did MoE run 11%–16% faster than Dense on H100, but only ~3% faster than Opt Dense in safe BF16 mode on RTX 5090?**  
   **A**: Two SM120 hardware differences: (1) RTX 5090 has a much larger FP8-to-BF16 throughput gap—our TE Linear microbenchmark measured `554 vs 227 TF/s (2.44×)`, consistent with the paper Table 2 nominal FP32-acc peak of `419 vs 209.5 TF/s (2.00×)`—making FP8 Dense very fast; (2) 32 GB VRAM forces `mbs=2`, where doubling kernel launches hits a CPU-dispatch wall (`2.79 ms` CPU vs `1.69 ms` GPU). Our fused routing, static FP8 weight cache, and CUDA Graphs rescued 5090 MoE from `+53.8%` slower down to `7.02s → 3.73s`; once we keep the 152k LM head in BF16 for stability, the LM head takes a larger share of step time, leaving Safe MoE v2 `+3%` ahead of Opt Dense (`+14.9%` over Paper P1).

4. **Q: Slide 11 says `PP=4` beats `PP=2` cross-node, yet Slide 13 runs `PP=2` on 16×5090—why?**  
   **A**: Different batch size and node topology: Slide 11 tested 4 GPUs (`2N×2G`) at small `GBS=64`, where `PP=2` had too few microbatches to hide inter-node AllReduce. Slide 13 runs 16 GPUs (`2N×8G`) at full `GBS=1536` (96 microbatches/step), which cleanly hides `PP=2` communication. When scaling out to 48–96 GPUs in Phase 2 (where microbatches drop to 32), we will re-benchmark `PP=2` vs `PP=4` on the target cluster.

5. **Q: Why did you reject FP8 LM Head on both H100 and RTX 5090?**  
   **A**: On both clusters, late-stage logit sharpening across the 152k vocabulary exceeded E4M3 blockwise precision, triggering `5×` gradient spikes after step 1,250 on H100 (`-1.39 pp`) and live divergence at step 5,200 on 5090 (`+0.164 nats`), independently confirming DeepSeek-V3's precision rule.

6. **Q: What remains on RTX 5090 to reach final 57.81 validation?**  
   **A**: Live `Opt Dense` has run continuously for 8+ days to `266.8B` tokens (`val loss 2.077`, `PPL 7.98`, `0 NaN`), and `Safe MoE v2` ran stably to `78.6B` (`+0.010` nats vs matched Opt Dense, with a 12.5k checkpoint-save OOM left to fix). Next steps are fixing MoE's checkpoint OOM, validating 48–96 GPU Phase-2 scaling, and running the full official 15-benchmark OpenCompass suite after full training finishes.
