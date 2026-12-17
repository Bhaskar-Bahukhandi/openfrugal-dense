# 09 — `OpenFrugal-Dense v1` Recipe Specification

*Verified open-source dense pretraining recipe (`openfrugal/`, `configs/`). Strictly **0% extra final inference memory or FLOPs** (`state_dict_match == True` with a standard dense `GELU` GPT baseline).*

---

## 1. Design Goal & Core Invariant

`OpenFrugal-Dense v1` targets the **practical engineering path** — maximizing compute savings over a standard 2023 dense pretraining recipe (`BF16`, `GELU`, no `QK-Norm`, `AdamW + Cosine`, unfiltered FineWeb, Standard 16K BPE) while enforcing three non-negotiable rules:

1. **Strict Final Inference Parity (`state_dict_match == True`):** Every deployed checkpoint has identical parameter count, layer layout, weight names, inference peak VRAM (`469 MB` at Scale S, `546 MB` at Scale M, `629 MB` at Scale L), and inference throughput (`0.49–0.50 MB/s` at S, `0.26–0.27 MB/s` at M, `0.19–0.20 MB/s` at L) to `baseline_2023`.
2. **Honest Compute Accounting:** All runs are compared at equal total training FLOPs (`flops = sum(steps * tokens_per_step * flops_per_token(active_layers))`), including proxy-scoring overhead when enabled.
3. **100% Open Reproducibility:** Open corpora, open CPU classifier (`ROC-AUC = 0.9285`), exact seed determinism, and single-GPU local execution on RTX 2050 (`<= 1,588 MB` peak training VRAM).

---

## 2. Final Component Stack (Earned by Scale-S Ratchet)

| Component | Baseline 2023 | `OpenFrugal-Dense v1` | Verification Evidence (`Scale S`, `3.50e+14` FLOPs) |
|---|---|---|---|
| **Final Architecture** | `GELU`, no `QK-Norm` | `GELU`, no `QK-Norm` (strict drop-in) | Beat `ReLU2+QKN` (`2.1843` vs `2.3285` mean5 bpb, `-0.6113 bpb` on code, `22.4%` faster train, `0.49` vs `0.32 MB/s` infer) |
| **LR Schedule** | Cosine (`0.02` warmup) | `WSD` (`warmup=2%`, `cooldown=25%`) | `2.6795 -> 2.5155` bpb (`1.44x` curve mult alone, `s_r1_gelu_wsd`) |
| **Hidden Optimizer** | `AdamW` | `PolarNorMuon` (`polar_express` deg-5 Remez NS, `ns_steps=5`, split Q/K/V, NorMuon row-RMS, CWD) | `2.4970 -> 2.4111` bpb (`1.50x -> 1.82x` curve mult, slightly ahead of Jordan NS `2.4124`) |
| **1D/Emb Optimizer** | `AdamW` | `CautiousAdamW` (`(u * g > 0)` mask) | Paired with `PolarNorMuon` (`muon_lr=0.02`, `emb_lr=0.001` at `d=256`, width-scaled via `transfer_lrs`) |
| **Sequence Curriculum** | Fixed `seq=512` | `SLW` (`slw_min=64`, `slw_frac=0.25`) | Enabled stable `2x` LR regime (`0.02` Muon) early in training |
| **Depth Curriculum** | Full depth `L` from step 0 | `grow_zero_id` (`L/2` for `30%` FLOPs -> `L` with `W_o=0, W_down=0` exact identity stack) | `2.4111 -> 2.3400` bpb (`1.82x -> 2.12x` curve mult on unfiltered web, zero loss jump) |
| **Tokenizer** | `std_bpe_16k` | `std_bpe_16k` (`4.084 B/tok` raw web) | Retained after `super_bpe_16k` failed `mean5` & `typo_swap` gates |
| **Data Track A (Self)** | Unfiltered FineWeb (`raw_web`) | `self_curated_web` (SHA-1 dedup + open TF-IDF/LogReg top-30% + 20% raw-web diversity floor) | Hits `2.2052` bpb at S, `2.0456` at M, `1.9564` at L (`5/5` TOST pass) |
| **Data Track B (Full)** | Unfiltered FineWeb (`raw_web`) | `edu_mix` (`75% FineWeb-Edu + 25% raw FineWeb`) + WSD cooldown on `anneal_mix` | Hits `2.1843` bpb at S, `2.0368` at M, `1.9585` at L (`5/5` TOST pass, top `ARC-Easy`) |

### The Strict Drop-In Finding (`GELU` without `QK-Norm`)
In initial architecture screening under `AdamW + WSD`, `ReLU^2 + QK-Norm` (`2.4970`) edged out `GELU + WSD` (`2.5155`) and `SwiGLU + QK-Norm` (`2.5416`). However, once `PolarNorMuon` (which already bounds weight matrix singular spectra via Newton-Schulz orthogonalization) and `grow_zero_id` were added, keeping `QK-Norm` and `ReLU^2` became **counterproductive**:
- **5-Domain mean bpb (Scale S):** `2.1843` (`s_v1_dropin_100`) vs `2.3285` (`s_v1_full_100`) — a **`-0.1442 bpb`** improvement.
- **Code bpb (`val_code`):** `3.3318` vs `3.9431` (**`-0.6113 bpb`** improvement).
- **Training wall-clock:** `217.1s` vs `279.8s` (**`22.4%` faster** per FLOP due to eliminating extra `QK-Norm` RMSNorm kernels on GPU).
- **Inference throughput:** `0.49 MB/s` vs `0.32 MB/s` (matching `baseline_2023`'s `0.50 MB/s`).

Consequently, `OpenFrugal-Dense v1` locks in standard `GELU` with `use_qk_norm=False`, making every checkpoint a literal weight-for-weight drop-in for standard dense GPT architectures.

---

## 3. Two Reproducible Open Data Tracks

### Track A: `openfrugal_v1_self_curated` (No LLM-Distilled Corpus Required)
Built entirely in [openfrugal/data.py](openfrugal/data.py) from raw FineWeb (`65,792` train documents, `~218 MB`):
1. **Exact Document Deduplication:** SHA-1 text deduplication (`65,790 / 65,792` docs kept after streaming dedup).
2. **Open Lightweight Classifier:** `TfidfVectorizer` + `LogisticRegression` trained on a small open contrastive seed (`3,227` raw FineWeb vs `1,995` FineWeb-Edu seed docs, `2.40M` seed tokens), reaching **`ROC-AUC = 0.9285`** on held-out seed validation in `26.8s`.
3. **High-Throughput CPU Scoring:** Scores all `65,790` raw FineWeb documents in `71.0s` (`926 docs/s`, `133.2s` total end-to-end CPU pipeline), retaining the top 30% (`19,737` docs, `84.9 MB`) mixed with a **20% raw-web diversity floor** (`self_curated_web`: `25.56M` tokens, `4.153 B/tok`).
4. **Result:** Nearly matches or beats `edu_mix + anneal_mix` on 5-domain average (`1.9564` vs `1.9585` bpb at Scale L) and achieves the best `val_web` (`1.7189`), `HellaSwag` (`31.0%`), and `LAMBADA ppl` (`19,954.4`) at Scale L.

### Track B: `openfrugal_v1_full` (`edu_mix` + Staged `anneal_mix` Cooldown)
1. **Pretrain Stage (first `75%` WSD steps):** `75% FineWeb-Edu + 25% unfiltered FineWeb` diversity floor (`edu_mix`, `33.64M` tokens).
2. **WSD Cooldown Stage (final `25%` steps):** Linear LR decay to `0` while switching batches to `anneal_mix` (`10.76M` tokens balancing web, edu, wiki, code, and stories).
3. **Result:** Dominates `val_edu` (`1.5725` at Scale L vs `1.5991` self-curated and `1.8694` baseline) and consistently scores highest on `ARC-Easy` (`31.4%` at S, `32.2%` at M, `32.0%` at L vs `25.6%–26.2%` baseline).

---

## 4. What Was Tested and Honestly Rejected

Three candidate ideas failed the pre-registered ratchet gates under fair accounting and were **excluded** from `v1`:

1. **`SuperBPE` (`super_bpe_16k`, rejected):** Lifting whitespace boundaries across the second half of merges compressed `raw_web` tokens by **`14.8%`** (`42.78M` vs `50.19M` tokens; `4.792` vs `4.084 B/tok`) and boosted inference throughput (`0.37` vs `0.32 MB/s` over `s_r3_grow_zero_id`), **but**:
   - `mean5` bpb regressed cleanly from `2.3400` (`s_r3_grow_zero_id`) to `2.3925` (`s_r4_superbpe`).
   - Perturbation robustness on `typo_swap` degraded by **`+2.35%`** relative to clean (`2.0605` vs `1.9488`, failing the `<= 2%` equivalence guard).
2. **`RHO-LOSS` (`rholoss=True`, rejected):** Online irreducible-loss holdout scoring consumed proxy forward FLOPs, leaving only `232` main gradient steps vs `403` at fixed `3.50e+14` FLOPs. Both `s_r5_rholoss_raw` (`2.5918` vs `2.4111`) and `s_v1_self_rholoss` (`2.6049` vs `2.3094`) regressed severely under honest FLOP accounting.
3. **`ReLU^2 + QK-Norm` & `SwiGLU + QK-Norm` (superseded by drop-in `GELU`):** While helpful under `AdamW`, both trailed strict drop-in `GELU` (`s_v1_dropin_100`: `2.1843`) by `+0.144` to `+0.357` bpb once `PolarNorMuon` + `grow_zero_id` were active, and `QK-Norm` imposed a measurable `-35%` inference throughput penalty (`0.32` vs `0.49 MB/s`).

---

## 5. Configuration Profiles & Exact Reproduction Commands

### Saved Profiles ([configs/](configs/))
- [configs/baseline_2023.json](configs/baseline_2023.json) — `AdamW`, cosine, `lr=0.001`, `GELU`, no `QK-Norm`, `raw_web`, `std_bpe_16k`.
- [configs/openfrugal_v1_self_curated.json](configs/openfrugal_v1_self_curated.json) — Track A (`self_curated_web`, `GELU`, `PolarNorMuon` `muon_lr=0.02`, `C-AdamW` `lr=0.001`, `WSD`, `SLW`, `grow_zero_id=true`, `grow_frac=0.30`).
- [configs/openfrugal_v1_full.json](configs/openfrugal_v1_full.json) — Track B (`edu_mix` + `anneal_mix`, identical optimizer/model settings).
- [configs/openfrugal_hopper_fp8.json](configs/openfrugal_hopper_fp8.json) — Optional cloud H100/B200 deployment profile (`TransformerEngine` FP8 DelayedScaling + FSDP).
- [configs/openfrugal_diloco_spot.json](configs/openfrugal_diloco_spot.json) — Optional preemptible multi-node profile using `openfrugal.optim.DiLoCoWrapper` (`H=200`, outer Nesterov `lr=0.7`, `momentum=0.9`).

### Reproduction Commands (Windows PowerShell)
```powershell
# 1. Verify tests (6 unit/integration tests covering model parity, optimizers, grow_zero_id, TOST, data)
.\.venv\Scripts\python.exe -m pytest tests/test_openfrugal.py -v

# 2. Build open corpora, open TF-IDF/LogReg curator, tokenizers, and packed uint16 shards
.\.venv\Scripts\python.exe -m openfrugal.data

# 3. Run full experimental pipeline (LR tune -> Scale S ratchet + GELU drop-in -> Scale M -> Scale L -> Evals)
.\.venv\Scripts\python.exe -m openfrugal.run_experiments --phase all

# 4. Verify all 54 run JSONs, print scaling tables, and regenerate plots
.\.venv\Scripts\python.exe -m openfrugal.scale_fit
```
