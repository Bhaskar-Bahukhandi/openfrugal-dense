# 05 — Sources

Numbers are as reported by the authors. Search to confirm current versions (arXiv IDs given where known).

**Recipes / existence proofs**
- DeepSeek-AI, *DeepSeek-V3 Technical Report* (arXiv:2412.19437): 2.788M H800 GPU-h, 14.8T tokens, 671B/37B MoE, FP8, MTP, aux-loss-free balancing, DualPipe.
- K. Jordan et al., *modded-nanogpt* (GitHub): GPT-2 124M speedrun records (Muon, FP8 head, QK-norm, ReLU², value embeddings, U-net skips, FlexAttention).
- A. Karpathy, *nanochat* (GitHub, 2025): GPT-2-grade model end-to-end for ~\$100 or less.
- Epoch AI / Ho et al., *Algorithmic Progress in Language Models* (arXiv:2403.05812): compute for fixed performance halves every ~8 months (95% CI 5–14).
- Gundlach et al., *On the Origin of Algorithmic Progress in AI* (2025): small-scale ablations don't stack to explain historical gains; gains depend on scale.

**Architecture**
- Dai et al., *DeepSeekMoE* (arXiv:2401.06066): fine-grained + shared experts.
- Ant Group / Ling team, *Towards Greater Leverage: Scaling Laws for Efficient MoE Language Models* (2025): efficiency leverage; 0.85B-active ≈ 6.1B dense at >7× less compute.
- Krajewski et al., *Scaling Laws for Fine-Grained Mixture of Experts* (arXiv:2402.07871).
- Gloeckle et al., *Better & Faster LLMs via Multi-token Prediction* (Meta, 2024).
- Du et al., *Stacking Your Transformers: A Closer Look at Model Growth for Efficient LLM Pre-Training* (NeurIPS 2024): G_stack, 7B at 194B vs 300B tokens.

**Optimizers & schedules**
- Liu et al. (Moonshot AI), *Muon is Scalable for LLM Training* / Moonlight (arXiv:2502.16982): ~2× compute efficiency vs AdamW.
- Wen et al., *Fantastic Pretraining Optimizers and Where to Find Them* (2025): speedup vs tuned AdamW 1.4× at 0.1B → ~1.1× at 1.2B.
- Yang et al., *Tensor Programs V: µTransfer* (arXiv:2203.03466); Cerebras-GPT (arXiv:2304.03208).
- Hu et al., *MiniCPM* (arXiv:2404.06395): WSD schedule.

**Data**
- Penedo et al., *The FineWeb Datasets* (arXiv:2406.17557): FineWeb-Edu.
- Li et al., *DataComp-LM (DCLM)* (arXiv:2406.11794).
- Maini et al., *Rephrasing the Web (WRAP)* (arXiv:2401.16380): ~3× speedup.
- Lin et al., *Rho-1: Not All Tokens Are What You Need* (arXiv:2404.07965).
- Muennighoff et al., *Scaling Data-Constrained Language Models* (arXiv:2305.16264): ≤4 epochs ≈ unique data.
- NVIDIA, *Nemotron-CC* (arXiv:2412.02595).

**Precision & distillation**
- NVIDIA, *Pretraining Large Language Models with NVFP4* (arXiv:2509.25149): 12B, 10T tokens, MMLU-Pro 62.58 vs 62.62 (FP8).
- Muralidharan et al., *Compact Language Models via Pruning and Knowledge Distillation* (Minitron, arXiv:2407.14679): up to 40× fewer tokens, ~1.8× family cost.
- Gemma Team, *Gemma 2* (arXiv:2408.00118): distillation for small models.

**Dense-compatible, train-time-only & universal methods (added 2026-12-09)**
- Shao, Meng, and Zhou (Tencent AI), *Beyond Next Token Prediction: Patch-Level Training for Large Language Models* (`shaochenze/PatchTrain`, 2024): compressed multi-token patch prediction + token-level alignment tail (~0.5× cost at 370M–2.7B).
- Apple ML Research, *Scaling Smart: Accelerating Large Language Model Pre-training with Small Model Initialization* (HyperCloning, `apple/ml-hypercloning`): function-preserving width expansion from a smaller pretrained model (2–4× acceleration).
- Liu et al. (UW / NVIDIA / AI2), *SuperBPE: Space Travel for Language Models* (2025): two-phase BPE lifting whitespace boundaries for multi-word superword tokens (up to 33% fewer tokens, 27% lower inference compute at fixed vocab).
- Li, Zhang, and He (Microsoft), *The Stability-Efficiency Dilemma: Investigating Sequence Length Warmup for Training GPT Models* (NeurIPS 2022): short-to-long sequence curriculum enabling larger batches/LRs and faster wall-clock convergence.
- Mindermann et al. (Oxford OATML), *Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt* (RHO-LOSS, ICML 2022): reducible holdout loss batch selection.
- Evans et al. (Google DeepMind), *Data Curation via Joint Example Selection (JEST)* (2024): super-batch selection via curated reference + online learner.
- Jiang et al., *Accelerating Deep Learning by Focusing on the Biggest Losers* (Selective Backprop, 2019): forward-score then skip backward pass on low-loss examples.
- Knyazev et al., *Accelerating Training with Neuron Interaction and Nowcasting Networks* (NiNo, ICLR 2025): neural graph weight trajectory prediction.
- Douillard et al. (Google DeepMind), *DiLoCo: Distributed Low-Communication Training of Language Models* (2023–2025): inner local SGD + outer Nesterov momentum across islands (500× less communication).
- Fan, Grave, and Joulin (Meta), *Reducing Transformer Depth on Demand with Structured Dropout* (LayerDrop, ICLR 2020): structured layer dropping during training.
- Arora, Cohen, and Hazan, *On the Optimization of Deep Networks: Implicit Acceleration by Overparameterization* (ICML 2018): theoretical basis for deep linear factorization (`RepLinear`).

**OpenFrugal-Dense v1 additions (added 2026-12-12)**
- Amsel et al., *Polar Express: Optimal Matrix Sign Methods and Their Application to Muon* (ICLR 2026): degree-5 Remez-optimal polynomial Newton-Schulz orthogonalization (`polar_express` coefficients).
- Liang et al., *Cautious Optimizers: Improving Training with One Line of Code* (ICLR 2026): sign-agreeing update masking (`(u * g > 0)`), applied here as Cautious AdamW (`C-AdamW`) on embeddings/norms/biases alongside Cautious Weight Decay (`CWD`).
- OLMo Team (AI2), *2 OLMo 2 Furious* / Dolmino Mix (2024–2025): WSD midtraining / high-quality annealing curriculum (`edu_mix` -> `anneal_mix` cooldown).
- HuggingFaceTB, *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model* (2025): multi-stage curriculum data mixing with code/wiki/stories annealing.
- Liu et al., *RegMix: Data Mixture as Regression for Language Model Pre-training* (ICLR 2025): regression-guided data mixture optimization inspiring balanced non-destructive mixing floors.
- Chen, Goodfellow, and Shlens, *Net2Net: Accelerating Learning via Knowledge Transfer* (ICLR 2016 / arXiv:1511.05641): `Net2DeeperNet` identity-layer initialization, paired here with `grow_zero_id` (`W_o=0`, `W_down=0` exact identity block stacking).
