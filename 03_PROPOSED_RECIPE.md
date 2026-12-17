# 03 — Proposed recipe: "Frugal Pretraining Stack" (FPS)

A combined design that borrows from open-source projects, arranged so each component can be **switched on separately and checked against a matched baseline** (see [04_VALIDATION_PROTOCOL.md](04_VALIDATION_PROTOCOL.md)). Nothing here is new as a single piece. What this proposes is the **combination plus a strict acceptance gate for each component**: a lever stays only if it shows no measurable loss.

## Design principle: "ratchet, don't leap"

```mermaid
flowchart TD
    S["Matched dense baseline<br/>(same tokens, same eval suite)"] --> L1
    L1["Add lever k at small scale<br/>(3 sizes, e.g. 150M / 600M / 1.5B active)"] --> T{"Equivalence test passes<br/>on every eval axis?<br/>AND cost-to-quality improves?"}
    T -- yes --> K["Keep lever, fit its scaling trend"]
    T -- no --> D["Drop or fix lever"]
    K --> X{"Gain stable or growing<br/>with scale?"}
    X -- yes --> N["Next lever (k+1)"]
    X -- "shrinking" --> W["Keep only if > noise at target scale<br/>(extrapolated)"]
    W --> N
    D --> N
    N --> L1
    N --> F["Final: one confirmation run at target scale<br/>vs a dense baseline at a smaller scale + scaling-law prediction"]
```

## Component sheet

| Layer | Choice | Source of inspiration | Why it's in |
|---|---|---|---|
| **Data** | FineWeb-Edu/DCLM-style classifier filter at a *moderate* threshold, plus a **diversity floor** (kept quota of general web, code, multilingual, dialogue); MinHash dedup; ≤4 epochs on the best slices | FineWeb-Edu, DCLM, Nemotron-CC, Muennighoff et al. | Largest lever; the diversity floor is there to limit long-tail damage |
| | 20–40% **rephrased** web (Wikipedia-style + Q&A style) made by a small open model, always mixed with real data | WRAP, Nemotron-CC | Extra 1.2–2.5×; never 100% synthetic |
| **Architecture** | Fine-grained MoE: 1 shared + 64–256 routed experts, top-k 6–8, aux-loss-free bias balancing; activation ratio 3–10% | DeepSeek-V3, Ling-2.0 | 3–7× compute leverage |
| | Attention: GQA or MLA, QK-norm, RoPE (+YaRN later), mix of sliding-window and global layers | Gemma 2/3, DeepSeek-V2/V3, modded-nanogpt | Stability + cheaper long context |
| | MTP head (depth 1) **only if active params ≥ ~3B** | DeepSeek-V3, Gloeckle et al. | Helps at scale, hurts small models |
| **Optimizer** | Muon (with decoupled weight decay + update-RMS matching, QK-clip) for 2-D hidden matrices; AdamW for embeddings/norms/router/head | Moonlight, Kimi K2, modded-nanogpt | 1.1–1.6× |
| **Schedule** | µP-style parameterization; WSD LR schedule; HPs tuned at ≤1% of target compute and transferred | Cerebras-GPT, MiniCPM | Removes large-scale sweeps; one run → many checkpoints |
| **Growth** | Train the first ~10–20% of tokens at ¼–½ depth, then G_stack to full depth | Stacking Your Transformers | ~1.5×; first lever to drop if it fails the gate |
| **Precision** | FP8 block-scaled GEMMs (Hopper) → NVFP4 with RHT + stochastic rounding + BF16 for last ~15% of layers (Blackwell) | DeepSeek-V3, NVIDIA NVFP4 | 1.8–3× throughput |
| **Systems** | Expert parallel + compute/comm overlap (DualPipe-style), FlashAttention-3, fused MoE kernels, async checkpointing, auto-restart | DeepSeek DeepEP/DualPipe, TorchTitan, Megatron-Core | MFU 40% → 55%+ |
| **Procurement** | Reserved/spot capacity with preemption-tolerant checkpointing | Common practice | 1.5–3× in \$ |

## Optional lever for model *families*
If you already have a strong model, smaller siblings should be **pruned + distilled** (Minitron-style), not trained from scratch. This gives the biggest per-model savings (up to 40× fewer tokens), but it doesn't make the flagship model any cheaper.

## Starter codebases to build on (all open source)
- **modded-nanogpt** (Keller Jordan et al.): fastest test bed for optimizer and architecture levers.
- **nanochat** (Karpathy): full-pipeline reference, cheap end-to-end checks.
- **OLMo 2 / OLMoE + Dolma** (AI2): fully open data, code and checkpoints, good for matched baselines.
- **TorchTitan / Megatron-Core**: FP8, MoE, parallelism at scale.
- **datatrove** (Hugging Face): the FineWeb/FineWeb-Edu data pipeline.
- **DeepSeek open infra** (DeepEP, DualPipe, DeepGEMM): MoE communication and FP8 kernels.

## Suggested phased plan (cheap → expensive)

| Phase | Scale | Budget (approx.) | Goal |
|---|---|---|---|
| 0 | modded-nanogpt / nanochat | 1 node, days | Reproduce baselines; set up eval harness |
| 1 | 125M–600M dense vs FPS levers one by one | 10³–10⁴ GPU-h | Gate each lever; fit trends at 3 sizes |
| 2 | 1–3B active MoE, full FPS stack | ~10⁴–10⁵ GPU-h | Measure real stacking (α) vs matched dense |
| 3 | Target scale, one run | — | Confirm against the scaling-law prediction |

Next: [04_VALIDATION_PROTOCOL.md](04_VALIDATION_PROTOCOL.md)
