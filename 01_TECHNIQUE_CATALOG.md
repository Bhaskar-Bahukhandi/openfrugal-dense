# 01 — Technique catalog: every major cost lever, with its evidence and its catch

Each lever is a **cost divisor at equal model quality** (2× = same quality for half the cost).
The "catch" column matters most: you asked for zero drawbacks, so every known trade-off is listed.

> [!IMPORTANT]
> Reported gains depend a lot on **scale, how well the baseline was tuned, and which benchmark you use**. Gains measured on small models often shrink at large scale (see the optimizer row and Gundlach et al. 2025). Treat single-paper numbers as upper bounds.

---

## A. Do fewer FLOPs per unit of quality (algorithmic)

| # | Lever | Open-source inspiration | Reported gain | Realistic range at scale | The catch (drawbacks) |
|---|---|---|---|---|---|
| A1 | **Fine-grained Mixture-of-Experts** (many small experts, shared expert, aux-loss-free balancing) | DeepSeekMoE / DeepSeek-V3 (671B total / 37B active), Ling-2.0, Qwen-MoE, OLMoE | Ling scaling-law paper: 0.85B-active MoE matched a 6.1B dense model with **>7× less compute** (1T tokens). Efficiency leverage grows with compute budget. | **3–7×** | Total parameters (and memory) are many times larger → more expensive serving hardware and harder to deploy on device. All-to-all communication, load-balancing, routing instability. Fine-tuning MoEs is fussier. **Training FLOPs drop, but the model is not the same thing as a dense model.** |
| A2 | **Data quality filtering** (model-based classifiers, dedup) | FineWeb-Edu, DCLM-Baseline, Nemotron-CC, Dolma | FineWeb-Edu matches baseline MMLU/ARC with **~8–10× fewer tokens** | **2–5×** across *broad* capabilities | Gains are benchmark-specific: knowledge/reasoning benchmarks jump, commonsense/long-tail/web-style knowledge benefit less and can get worse. Aggressive filtering shrinks the unique token pool (matters for large models) and can reduce diversity (dialects, informal text, niche topics). |
| A3 | **Synthetic rephrasing of web text** | WRAP (Apple/CMU), Nemotron-CC synthetic, Phi series | WRAP: **~3× faster pretraining**, up to 5× less data (small scale) | **1.2–2.5×** | Generating the data costs compute (a 7B rephraser over trillions of tokens is not free). Risk of style collapse, hallucinations introduced by the rephraser, distribution narrowing. Gains at frontier scale are less well documented. |
| A4 | **Selective token loss** (only train on "useful" tokens) | Rho-1 | Matched DeepSeekMath with **3% of tokens** — in *math continued pretraining* | **1.0–1.5×** for general pretraining (unproven) | Needs a reference model. Huge headline number comes from a narrow domain; it does not transfer 1:1 to general pretraining. Still does a full forward pass on the skipped tokens, so FLOP savings are smaller than token savings. |
| A5 | **Matrix-aware optimizers** (Muon, SOAP, NorMuon) | modded-nanogpt, Moonlight (Moonshot AI), Kimi K2 (MuonClip) | Moonlight: **~2×** (≈52% of AdamW FLOPs) | **1.1–1.6×** | Wen et al. 2025 ("Fantastic Pretraining Optimizers…"): against a *well-tuned* AdamW the speedup is **1.4× at 0.1B, shrinking to ~1.1× at 1.2B**. Needs extra care at scale (weight decay, update-RMS matching, QK-clip for logit blow-ups). Newton–Schulz adds compute and communication. |
| A6 | **Architecture tweaks**: QK-norm, RoPE, SwiGLU/ReLU², logit soft-capping, value embeddings, U-net skips, sliding-window + global attention | modded-nanogpt, Gemma 2/3, OLMo 2 | Each gives a few % to ~20% at small scale | **1.1–1.4×** combined | Many are tuned for small models and fade at scale. Some (e.g., sliding windows) can hurt long-context retrieval if overdone. |
| A7 | **Multi-token prediction (MTP)** | DeepSeek-V3, Meta (Gloeckle et al. 2024) | Better sample efficiency at larger sizes; also allows speculative decoding | **1.0–1.2×** | Meta found it *hurts small models* and helps mainly ≥ several-B parameters and on code. Adds head parameters and compute. |
| A8 | **Model growth / stacking** (train small, then grow depth) | G_stack ("Stacking Your Transformers", NeurIPS 2024) | 7B model reached target loss with **194B vs 300B tokens (~1.5×)** | **1.0–1.5×** | Measured mostly on loss; less evidence on downstream behaviour at frontier scale. When/how much to grow needs tuning. |
| A9 | **Distillation from a teacher** (logit KD during pretraining; prune + distill) | Gemma 2/3 small models, NVIDIA Minitron | Minitron: **up to 40× fewer tokens** per derived model, **~1.8×** for a whole family | Large for *small* models; **≈0 for the frontier model itself** | You need a stronger teacher that someone already paid for. The student is capped by the teacher. Storing/computing teacher logits is costly. Doesn't make the *first* frontier model cheaper. |
| A10 | **Data repetition** instead of new data | Muennighoff et al. 2023 | Up to **~4 epochs ≈ as good as unique data** | Lets you filter harder without running out of tokens | Beyond ~4 epochs the value of repeated data decays quickly; memorization risk. |

## B. Do the same FLOPs for fewer dollars (systems & hardware)

| # | Lever | Inspiration | Reported gain | Realistic | The catch |
|---|---|---|---|---|---|
| B1 | **FP8 training** (fine-grained block scaling) | DeepSeek-V3, Transformer Engine, modded-nanogpt | 2× peak tensor-core throughput vs BF16 | **1.3–1.6×** realised end-to-end | Needs careful scaling recipes; some layers stay BF16; rare loss spikes. |
| B2 | **NVFP4 (4-bit) training** | NVIDIA "Pretraining LLMs with NVFP4" (12B hybrid Mamba-Transformer, 10T tokens) | Matched FP8: MMLU-Pro **62.58 vs 62.62** | another **1.4–2×** over FP8 on Blackwell-class GPUs | Only on newest hardware. Requires random Hadamard transforms, 2D block scaling, stochastic rounding, and keeping ~15% of layers in BF16. Very little independent replication yet; tiny but non-zero loss gap is typical. |
| B3 | **Higher MFU** (compute/comm overlap, DualPipe, fused kernels, FlashAttention-3, fewer failures/restarts) | DeepSeek DualPipe/DeepEP, Megatron-Core, TorchTitan | Typical MFU 35–45% → 55–60% | **1.2–1.6×** | Heavy engineering investment. |
| B4 | **No wasted runs**: µP / µTransfer, WSD (warmup-stable-decay) schedule, small-scale scaling-law fits | Cerebras-GPT, MiniCPM, DeepSeek LLM scaling studies | Avoids most large-scale HP sweeps and failed runs; WSD lets one run serve many budgets | **1.1–1.5×** on the *total* project cost | µP has some subtle failure modes; transfer is better across width than depth. |
| B5 | **Cheaper compute procurement**: spot / reserved / owned hardware, cheaper regions | Common practice (e.g., DeepSeek owning clusters) | On-demand vs reserved/owned often 1.5–3× | **1.5–3×** in $ (not FLOPs) | Spot preemption, capital cost, availability, operational work. |

---

## C. Public "existence proofs" of large cost drops

| Example | What happened | Why it does **not** prove "100× with 0 drawbacks" |
|---|---|---|
| **GPT-2 → nanochat** | Karpathy estimates GPT-2 cost ~\$43K in 2019; nanochat reaches GPT-2-grade CORE score for ~\$50–100 (≈ 400–600×). | Took ~6 years and includes **several hardware generations**; measured on one aggregate metric (CORE) for a tiny model. |
| **modded-nanogpt speedrun** | GPT-2 124M to val loss 3.28 on FineWeb: from ~45 min (llm.c) to a few minutes or less on 8×H100; tokens from 10B to well under 1B. | Optimizes **one validation loss at one tiny scale**; many tricks are known not to transfer cleanly to large models. |
| **DeepSeek-V3** | 2.788M H800 GPU-hours (~\$5.6M at \$2/h) for 14.8T tokens; frontier-class quality at the time. | ~\$5.6M is final-run GPU rental only (not research, ablations, data, staff). Achieved with MoE + FP8 + MTP + systems — i.e., **most levers are already used up** in this recipe. |
| **Epoch AI** | Compute needed for a fixed LM performance level halves roughly every **~8 months** (95% CI 5–14 months). | 100× ≈ 6.6 halvings ≈ **4–5 years** of field-wide progress at that pace. |

Next: [02_COST_STACK_ANALYSIS.md](02_COST_STACK_ANALYSIS.md)
