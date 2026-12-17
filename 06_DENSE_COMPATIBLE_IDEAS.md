# 06 — Dense-Compatible & Universal Ways to Cut Pretraining Cost (0 Extra Final Memory)

> [!IMPORTANT]
> **Can one universal "formula" cut pretraining cost 100× for ChatGPT, Claude, local models, and custom models with 0% drawbacks and 0% extra final memory?**
> **Honest answer: No — not 100× over today's already-efficient frontier pipelines, and never with 0% trade-offs.**
>
> 1. **Shallow scaling-law exponent:** Pretraining reducible loss roughly follows $L(C) - E \approx A C^{-\gamma}$ with Chinchilla exponent $\gamma = \alpha\beta / (\alpha + \beta) \approx 0.15$ (whereas Kaplan's total-loss slope without subtracting the irreducible floor $E \approx 1.69$ is ~`0.05`). Because $100^{0.1535} \approx 2.0$, a 100× FLOP cut leaves roughly 2× higher reducible loss unless a new method halves reducible loss at fixed compute across every capability axis.
> 2. **Fixed dense capacity $N$:** Excluding deployed Mixture-of-Experts rules out the single biggest FLOP-per-token lever (3–7×), because a dense model of size $N$ must store all knowledge inside the same $N$ inference parameters.
> 3. **Frontier labs already use most proven levers:** Adding a technique to a 2023 dense Llama-2-style recipe can plausibly reach ~60–150× in total dollars (or ~37–80× in pure FLOPs). Against a 2025/2026 frontier dense recipe that already curates data, uses FP8, and optimizes MFU, the remaining realistic headroom is **~11–18× in dollars (~9–14× in FLOPs)** — nowhere near 100×. *(Note: the dense frontier row reads slightly higher than the MoE DeepSeek-V3 row below only because `DENSE_LEVERS` includes four newer, less-proven levers—SuperBPE, PatchTrain, RHO-LOSS/JEST, and HyperCloning/growth—that MoE models could also adopt.)*

## Cost-stack comparison (from [cost_stack_model.py](cost_stack_model.py))

| Regime & Baseline | α = 1.00 (no overlap) | α = 0.85 (realistic) | α = 0.70 (conservative) | P(≥ 100×) at α = 0.85 |
|---|---:|---:|---:|---:|
| **MoE allowed** vs 2023 dense recipe | 443.2× | 177.7× | 71.2× | 90% |
| **MoE allowed** vs 2025 DeepSeek-V3-class | 10.9× | 7.6× | 5.3× | 0% |
| **Dense-only (0 extra VRAM)** vs 2023 dense | 367.2× | 151.4× | 62.4× | 82% |
| **Dense-only (0 extra VRAM)** vs 2025/26 frontier dense | 30.2× | 18.1× | 10.9× | 0% |
| **Dense-only FLOPs-only** vs 2023 dense | 173.3× | 80.0× | 36.9× | — |
| **Dense-only FLOPs-only** vs 2025/26 frontier dense | 21.6× | 13.6× | 8.6× | — |

---

## Core creative framing: Asymmetric Train-Time Capacity

If final inference memory is strictly capped at the baseline dense model, where can new algorithmic savings come from? **Asymmetric train-time capacity**: spend extra memory, extra heads, temporary factorization, or external proxy scorers *only during training*, then algebraically merge, collapse, or discard them before shipping.

```mermaid
flowchart LR
    T["Train-time model<br/>(extra heads, factorized matrices,<br/>superwords, growth, proxy data selector)"] -->|"Algebraic merge / collapse / drop<br/>(zero runtime overhead)"| D["Deployed dense model<br/>(0% extra params, 0% extra VRAM,<br/>identical state_dict to baseline)"]
```

---

## 10 Dense-Compatible Families (Mechanisms, Leverage, and Catches)

| # | Family | Mechanism & Open-Source Precedent | Realistic Leverage | Honest Catches (Why it isn't 0% drawback) |
|---|---|---|---|---|
| 1 | **Cross-boundary tokenization (`SuperBPE`)** | Phase I learns standard subwords; Phase II merges frequent multi-word spans across spaces ("by the way") at the *same* vocab size (`Liu et al., 2025`). | **1.2–1.5×** (up to 33% fewer tokens, +inference throughput) | Multi-word tokens are sensitive to whitespace/typos/casing; harder to align token boundaries for character-level tasks, code indentation, or exact formatting. |
| 2 | **Progressive patch-to-token pretraining (`PatchTrain`)** | Train most early steps on compressed $K$-token patches (cutting sequence length $K\times$), then switch to $K=1$ tokens (`Shao et al., 2024`). | **1.2–1.8×** (reported ~2× at 370M–2.7B) | Needs a high-FLOP $K=1$ alignment tail; our 4.7M-param byte-level screen showed severe regression (`-0.52` to `-1.11 bpb` in `delta_bpb`) when the $K=1$ tail was too short. |
| 3 | **Train-time capacity collapsed to dense** | (a) Deep linear factorization $W = AB$ (`RepLinear`, `Arora et al., 2018`) merged losslessly after training; (b) train-time MoE collapsed to one MLP via attraction + mean/KD; (c) midpoint deep supervision / MTP discarded at deploy. | **1.0–1.3×** (mostly unproven at scale) | Factorization adds train-time matmul FLOPs (`RepLinear` regressed `-0.249 bpb` in our screen); MoE-to-dense collapse causes an accuracy shock (`1.810 -> 2.164 bpb` in our screen) unless repaired with heavy distillation. |
| 4 | **Function-preserving / depthwise growth** | Train shallow (`G_stack`, NeurIPS 2024) or narrow (`HyperCloning`, Apple) first, then expand into the final dense architecture. | **1.2–2.0×** (up to 2–4× when cloning from an existing smaller sibling) | Changing depth/width mid-run breaks momentum/Adam buffers and requires re-warmup; `HyperCloning` assumes you already have a smaller pretrained model. |
| 5 | **Stochastic depth / `LayerDrop` curriculum** | Randomly skip transformer blocks early in training (`Fan et al., 2020`), running all blocks during cooldown. | **1.0–1.05×** | Hurts shallow models heavily (`-0.412 bpb` at 6 layers in our screen); only plausible on very deep networks (e.g., 48+ layers). |
| 6 | **Learnable excess-loss selection (`RHO-LOSS` / `JEST`)** | Train a tiny reference proxy on clean holdout data and a shadow proxy online; prioritize batches maximizing reducible loss (`nll_shadow - nll_ref`), unlike naive high-loss `Selective Backprop`. | **1.1–2.0×** (higher on noisy web data / `Rho-1` narrow domains) | Ref proxy + scoring pass costs extra FLOPs (9% of budget in our screen); naive `Selective Backprop` wastes a 2× forward pool and lost `-0.383 bpb` in our test. |
| 7 | **Data curation + diversity floors + rephrasing** | Classifier filtering (`FineWeb-Edu`, `DCLM`) paired with diversity quotas plus synthetic rephrasing (`WRAP`, `Nemotron-CC`). | **2.5–7×** combined vs raw web | Filtering biases capability toward academic/clean text unless guarded by diversity floors; synthetic rephrasing costs upfront inference compute and risks mode collapse. |
| 8 | **Trajectory-level optimization (`Muon`, `DiLoCo`, `NiNo`, `EMA`)** | Matrix orthogonalization (`Muon`), outer Nesterov momentum over inner steps (`DiLoCo`), learned weight nowcasting (`NiNo`), and bias-corrected `EMA`. | **1.1–1.6×** | `Muon` gave a huge `+0.287 bpb` win in our 4.7M lab, but `Wen et al. (2025)` showed its gain shrinks to `~1.1×` vs tuned AdamW at `1.2B`. Short-horizon `extrap` and `ema` hurt in our 295-step screen. |
| 9 | **Ultra-low precision (`FP8` -> `NVFP4`)** | Fine-grained block-scaled FP8 (`DeepSeek-V3`) or NVFP4 with Random Hadamard Transforms + stochastic rounding (`NVIDIA 2025`). | **1.8–3.0×** | Can actually *reduce* final weight memory if deployed quantized, but NVFP4 requires Blackwell-class hardware and ~15% BF16 anchor layers. |
| 10 | **Low-communication distributed training (`DiLoCo`)** | Sync weights only every $H$ steps (500× less bandwidth) across heterogeneous or preemptible cloud islands (`Douillard et al., 2023–2025`). | **1.5–3.0×** in **\$** (not FLOPs) | Requires managing multi-island checkpoints and tuning outer Nesterov momentum; does not cut raw FLOP count. |

---

## Creative Frontier Moonshots (Unproven at Scale)

1. **Looped / recurrent-depth transformers:** Share weights across depth iterations so a 2B-parameter model spends 8B-equivalent compute per token. *Important trade-off:* keeps **inference memory** flat, but increases **inference FLOPs and latency** per token.
2. **Cross-generation weight hypernetworks / foundation initializers:** Instead of random initialization for every new training run, learn a universal small-to-large initialization projector (extending `HyperCloning` across families/depths) so every new model starts halfway down the loss curve.
3. **Joint Patch-to-SuperBPE + Growth + RHO-LOSS synthesis:** Begin on ultra-compressed text (multi-word SuperBPE tokens wrapped in $K=2$ patches) inside a half-depth `Muon`-trained model filtered by `RHO-LOSS`, then expand depth, unwrap patches, and decay LR via `WSD`. Requires large-scale (≥ 1B, ≥ 100B tokens) validation before any zero-drawback claim can be made.

For real measured numbers (both winners and failures) on our local RTX 2050 test bench, see [07_EXPERIMENT_RESULTS.md](07_EXPERIMENT_RESULTS.md).
