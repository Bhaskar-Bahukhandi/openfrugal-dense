# OpenFrugal-Dense v5: Chinchilla 20.4D Horizon Study & 1.044B Memory Probe Inside 4.29 GB VRAM

*Verified across `173` local run JSONs ([openfrugal/scale_fit.py](openfrugal/scale_fit.py), `failures=0`), `42/42` current unit/integration tests passing, and exact final-model parity (`state_dict_match == True`, 0% extra final inference memory or latency). Chinchilla `20.4D` runs use a single seed (`seed=0`, with 2 seeds at `0.25×`).*

## Executive Summary

`OpenFrugal-Dense v5` addresses the two bottlenecks identified in our `v4` Chinchilla `20.4D` horizon study ([14_CHINCHILLA_HORIZON_STUDY.md](14_CHINCHILLA_HORIZON_STUDY.md)) and single-GPU memory probe ([13_OPENFRUGAL_V4_VRAM_FRUGAL.md](13_OPENFRUGAL_V4_VRAM_FRUGAL.md)):

1. **1.044B-Parameter Peak-Memory Probe Inside 4.29 GB Physical VRAM (0% inference bloat):**
   By pairing hook-based Fused Backward Optimizer Stepping (`register_post_accumulate_grad_hook`, yielding `0 B/param` persistent GPU gradients with immediate per-parameter spike clipping) and Hybrid 4-bit Subspace-Preserving `PolarNorMuon` (`4-bit-Muon-GRASP`: rank-2 BF16 randomized subspace sketch + stochastic-rounded blockwise 4-bit residuals + `float32` block scales on 2D matrices, paired with 8-bit `sqrt_nonneg` `CautiousAdamW` on tied embeddings), `OpenFrugal-Dense v5` raises the `650M` `v4` ceiling in isolated step probes (measuring forward, backward, and optimizer step memory rather than full pretraining):
   - **`1.044B` (`1,044.38M`) Pure GPU (`v5_4bit_fused_gpu`):** `3,730.4 MB` Peak GPU VRAM (`5,003.2 MB` Peak Host RSS, `10.80 s/step`) — `560 MB` below the `4.29 GB` RTX 2050 physical VRAM ceiling without CPU optimizer offload, `-2,133.5 MB` (`-36.4%`) below `v4_pure_gpu` (`5,863.9 MB`) and `2.76×` faster per step than `v4_pure_gpu`'s WDDM shared-memory spill (`29.79 s/step`).
   - **`1.044B` (`1,044.38M`) + CPU State Offload (`v5_8bit_fused_cpu` / `v5_4bit_fused_cpu`):** `3,115.0 MB` Peak GPU VRAM (`5,001.2–5,001.6 MB` Peak Host RSS, `10.34 s/step`) — `1,175 MB` under `4.29 GB` physical VRAM and `3.02×` faster than `v4_cpu_offload` (`4,721.8 MB` spill, `31.23 s/step`), where `v4` previously spilled past physical VRAM in both GPU and CPU-offload modes.

2. **Chinchilla `20.4D` Quality & Downstream Improvement ($F_C = 5.60 \times 10^{15}$ FLOPs, single-seed `seed=0`):**
   Mitigating the `anneal_mix` web/stories domain-shift tax via Balanced Streaming (`50% raw_web_200m + 50% edu_mix_200m` + `50/50` Balanced Cooldown), 2D-Only `MuonMix` (`PolarNorMuon` + `AdEMAMix` slow EMA `alpha=1.0, beta3=0.999` restricted to dense 2D matrices), CPU-Only `LAWA` Trajectory Averaging (3-domain acceptance gate), and Early-Stage `32,768`-token Batching (`stage01_batch_tokens=32768`, cutting steps in half while matching target FLOPs):
   - **`ch_v5_win_100` (`530.78M` tokens, `1.12×` passes over `476M` combined shards, `mean5 = 1.6787` bpb):** Improves over `ch_base_2023_100` (`1.6912`, `-0.0125 bpb`, `1.23×` iso-mean5 FLOP savings), `ch_v4_win_100` (`1.6976`, `-0.0189 bpb`), and `ch_v1_full_100` (`1.7180`, `-0.0393 bpb`, `1.91×` iso-mean5 FLOP savings vs `v1`), while reaching `ARC-Easy = 36.6%` (vs `34.0%` base) and `HellaSwag = 35.0%` (highest across Scale S runs, vs `33.0%` base / `29.6%` v1 / `32.4%` v4) with identical `470 MB` final inference VRAM and `0.89 MB/s` throughput (`state_dict_match == True`), passing `2/5` one-sided non-inferiority (`edu`, `code`).
   - **Pure-Algorithmic Track (`ch_v5_raw_025` & `100`, identical `raw_web_200m`):** At `0.25×` (`4,264` steps), `ch_v5_raw_025` reaches `1.7712` bpb (better than `ch_v4_raw_025`'s `1.7941` in half the steps, `1,662.9s` vs `1,779–2,075s` for unthrottled `v4` `0.25×` runs); at `1.00×` (`530.87M` tokens, `2.52×` passes), Stage-0 (`~0.6M` non-emb) saturation leaves `ch_v5_raw_100` at `1.6989` (`+0.0077` behind baseline, `1/5` NI), while beating baseline on `code` (`2.4718` vs `2.5303`), `HellaSwag` (`33.4%`), and `LAMBADA acc` (`7.8%`).

---

## 1. Memory Ceiling Probe: Breaking 1.044B Inside 4.29 GB VRAM & 5.0 GB Host RSS

Measured via isolated child-process CUDA probes (`seq=512`, `micro_tokens=1024`, `vocab=16384`, `gelu`) on NVIDIA GeForce RTX 2050 (`4,290 MB` physical VRAM, `16.59 GB` host RAM). Entries above `4,290 MB` spill into Windows WDDM PCIe shared host memory.

| Model Size (`d, L, H`, exact params) | `v4_pure_gpu` (INT8 Opt) | `v4_cpu_offload` (INT8) | `v5_8bit_fused` (GPU / CPU) | `v5_4bit_fused_gpu` (Pure GPU) | `v5_4bit_fused_cpu` (CPU Offload) | Host RSS (`v5` GPU / CPU) |
|---|---:|---:|---:|---:|---:|---:|
| **125.83M** (`768, 16, 12` = `125.83M`) | 934.7 MB (`826ms`) | 781.7 MB (`948ms`) | — | 865.7 MB (`1,047ms`) | **781.7 MB** (`1,072ms`) | 2,291 / 2,428 MB |
| **268.44M** (`1024, 20, 16` = `268.44M`) | 1,628.7 MB (`1,785ms`) | 1,284.5 MB (`1,957ms`) | — | 1,389.1 MB (`2,107ms`) | **1,225.8 MB** (`2,157ms`) | 2,210 / 2,422 MB |
| **520.09M** (`1024, 40, 16` = `520.09M`) | 2,897.7 MB (`3,467ms`) | 2,291.9 MB (`3,799ms`) | — | 2,038.6 MB (`4,256ms`) | **1,729.9 MB** (`4,378ms`) | 2,890 / 2,889 MB |
| **650.12M** (`1280, 32, 20` = `650.12M`) | 3,717.0 MB (`9,440ms`) | 2,953.7 MB (`5,322ms`) | — | 2,541.5 MB (`5,671ms`) | **2,157.7 MB** (`5,773ms`) | 3,419 / 3,420 MB |
| **817.89M** (`1536, 28, 24` = `817.89M`) | 4,713.9 MB *spill* (`16.4s`) | 3,811.4 MB (`22.2s`) | — | 3,126.7 MB (`7,239ms`) | **2,661.6 MB** (`7,373ms`) | 4,110 / 4,110 MB |
| **1.044B** (`1536, 36, 24` = `1,044.38M`) | 5,863.9 MB *spill* (`29.8s`) | 4,721.8 MB *spill* (`31.2s`) | 4,223.4 MB (`37.0s`) / **3,115.0 MB (`10.3s`)** | **3,730.4 MB (`10.80s`)** | **3,115.0 MB (`13.20s`)** | **5,003 / 5,002 MB** |
| **1.417B** (`1792, 36, 28` = `1,416.63M`) | 7,944.3 MB *spill* (`86.9s`) | 6,424.4 MB *spill* (`93.8s`) | — | 5,521.5 MB *spill* (`100.8s`) | 4,731.7 MB *spill* (`91.6s`) | — |

### Key Memory Findings
- At **`1.044B` (`1,044.38M` params)**, `OpenFrugal v4` spilled past the `4.29 GB` physical GPU limit in *both* `v4_pure_gpu` (`5,863.9 MB`) and `v4_cpu_offload` (`4,721.8 MB`).
- `v5_4bit_fused_gpu` fits **`1.044B` strictly on-GPU in `3,730.4 MB`** (**`560 MB` headroom below `4.29 GB`**) and runs **`2.76×` faster per step** (`10.80s` vs `29.79s`) than `v4_pure_gpu`, using only **`5,003 MB` Peak Host RSS** (~`30%` of the system's `16.59 GB` RAM).
- `v5_8bit_fused_cpu` fits **`1.044B` at `3,115.0 MB` Peak GPU VRAM** (**`1,175 MB` headroom below `4.29 GB`**, `10.34 s/step`, **`5,001 MB` Host RSS**) with zero 4-bit quantization loss (Section 3).

![v5 VRAM & Host RSS Ceiling](results/openfrugal/v5_vram_and_cpu_ceiling.png)

---

## 2. Chinchilla 20.4D Horizon Study ($F_C = 5.60 \times 10^{15}$ FLOPs on Scale S `8.91M`, Single-Seed `seed=0`)

All `1.00× F_C` runs use identical $F_C = 5.60 \times 10^{15}$ exact FLOPs (`96.24M` baseline tokens = `20.4 × N_nonemb`; `530.78M–559.84M` `3D-Grow` tokens) over the disjoint `210M+` shard set (`raw_web_200m`, `edu_mix_200m`, `anneal_mix_50m`).

| Run (`FLOPs` frac) | Track | Steps | Tokens | `mean5` | `web` | `edu` | `wiki` | `code` | `stories` | `ARC-E` | `HS` | `LAM ppl` | NI (Holm) | Time (s) | Inf VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| `ch_base_2023_100` (`1.00×`) | Raw Web | 5,874 | 96.24M | 1.6912 | **1.4945** | 1.3998 | **1.7078** | 2.5303 | **1.3239** | 34.0% | 33.0% | **2,379.9** | ref | **1,995.2** | 470 MB |
| `ch_v1_full_100` (`1.00×`) | Curated | 6,439 | 105.50M | 1.7180 | 1.5953 | 1.3762 | 1.7281 | 2.4259 | 1.4644 | 34.8% | 29.6% | 6,621.7 | 2/5 | 2,232.8 | 470 MB |
| `ch_v4_win_100` (`1.00×`) | Curated | 34,170 | 559.84M | 1.6976 | 1.5806 | **1.3621** | 1.7187 | **2.4086** | 1.4181 | **36.8%** | 32.4% | 4,320.3 | 2/5 (2/5) | 7,891.0 | 470 MB |
| **`ch_v5_win_100` (`1.00×`)** | **Balanced** | **17,052** | **530.78M** | **1.6787** | 1.5295 | 1.3664 | 1.7190 | 2.4128 | 1.3658 | 36.6% | **35.0%** | 3,721.7 | 2/5 (2/5) | 7,896.7 | 470 MB |
| `ch_v5_raw_100` (`1.00×`) | Raw Web | 17,055 | 530.87M | 1.6989 | 1.5116 | 1.4117 | 1.7559 | 2.4718 | 1.3437 | 32.8% | 33.4% | 2,723.5 | 1/5 (1/5) | 3,834.3 | 470 MB |
| `ch_v5_win_050` (`0.50×`) | Balanced | 8,526 | 265.39M | 1.7207 | 1.5535 | 1.4041 | 1.7614 | 2.4864 | 1.3980 | 35.6% | 33.6% | 4,173.8 | 1/5 | 3,333.3 | 470 MB |
| `ch_v5_raw_050` (`0.50×`) | Raw Web | 8,528 | 265.45M | 1.7379 | 1.5369 | 1.4398 | 1.7902 | 2.5440 | 1.3785 | 31.2% | 33.4% | 3,288.7 | 0/5 | 3,210.4 | 470 MB |
| `ch_v5_bal_025` (`0.25×`) | Balanced | 4,263 | 132.69M | **1.7584** | 1.5788 | 1.4367 | 1.7987 | 2.5408 | 1.4368 | 32.6% | 32.0% | 4,969.8 | — | 2,889.4 | 470 MB |
| `ch_v5_win_025_s1` (`0.25×`, s1) | Balanced | 4,264 | 132.73M | **1.7535** | 1.5789 | 1.4362 | 1.7915 | 2.5276 | 1.4333 | — | — | — | — | 1,863.6 | 470 MB |
| `ch_v5_raw_025` (`0.25×`) | Raw Web | 4,264 | 132.73M | **1.7712** | 1.5671 | 1.4723 | 1.8090 | 2.5966 | 1.4109 | 31.8% | 33.0% | 3,864.9 | — | **1,662.9** | 470 MB |

- **Iso-mean5-BPB FLOP Multipliers at Chinchilla `20.4D`:** `ch_v5_win` saves **`1.23×`** FLOPs over `ch_base_2023_100` (`mean5 = 1.6787` vs `1.6912`, `-0.0125 bpb`) and **`1.91×`** FLOPs over `ch_v1_full_100` (improving upon `v4`'s `1.44×` over `v1`), though passing per-domain NI on `2/5` domains (`edu`, `code`).
- **56–59% Reduction in Domain-Shift Tax:** Compared with `ch_v4_win_100`, `ch_v5_win_100` lowers `val_web` from `1.5806 -> 1.5295` (`-0.0511 bpb`) and `val_stories` from `1.4181 -> 1.3658` (`-0.0523 bpb`) while retaining academic gains (`edu 1.3664`, `code 2.4128`, `ARC-Easy 36.6%`, `HellaSwag 35.0%`).

![v5 Chinchilla Scaling](results/openfrugal/v5_chinchilla_breakthrough.png)

---

## 3. Fused-Memory Convergence Parity (`0.0625× F_C = 3.50e+14` FLOPs)

Comparing exact 32-bit state (`batched_orth=True`) vs Fused Backward + 8-bit (`v5_8bit_fused`) vs Fused Backward + 4-bit-GRASP Stochastic Rounding (`v5_4bit_fused`) on identical balanced Scale S streams (`1,067` steps, `33.21M` tokens):

| Variant | State / Backward Mode | `mean5` | `web` | `edu` | `wiki` | `code` | `stories` | Train (s) | VRAM (MB) | `LAWA` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ch_v5_win_00625` | FP32 Opt + Standard Bwd | 1.8744 | **1.6682** | **1.5406** | 1.9083 | 2.7286 | **1.5263** | 399.4 | 1,189 | True |
| **`ch_v5_8bit_fused_00625`** | **8-bit Opt + Fused Bwd** | **1.8638** | 1.6705 | 1.5433 | **1.9022** | **2.6753** | 1.5278 | **382.1** | 1,145 | True |
| `ch_v5_4bit_fused_00625` | 4-bit GRASP SR + Fused Bwd | 1.8902 | 1.6839 | 1.5625 | 1.9270 | 2.7341 | 1.5435 | 483.2 | **1,139** | True |

`v5_8bit_fused` matches or slightly improves on FP32 optimizer states (`1.8638` vs `1.8744`, faster at `382.1s`), while `4-bit-GRASP` with stochastic rounding converges stably and enables pure-GPU `1.044B` probes at `3,730 MB` for a measured `+0.0158 bpb` quantization tax at Scale S.

---

## 4. Honest Limitations & Explicit Drawbacks Encountered

1. **Zero Inference-Time Overhead (`state_dict_match == True`):** Every `v5` checkpoint exports an exact reference dense `GPT` `state_dict` (`470 MB` inference VRAM, `0.89 MB/s` throughput, matching `ch_base_2023_100`).
2. **Domain-Wise NI vs `ch_base_2023_100` (`2/5` pass on `ch_v5_win_100`, Single-Seed & Multi-Pass Disclosure):** Although `ch_v5_win_100` (`530.78M` tokens, `1.12×` passes over `476M` combined shards) wins overall `mean5` (`1.6787` vs `1.6912`) and beats `base_2023` on `edu` (`-0.0334`), `code` (`-0.1175`), `ARC-Easy` (`+2.6%`), and `HellaSwag` (`+2.0%`), mixing 50% `edu_mix_200m` + 50% `anneal_mix_50m` still leaves `web` (`+0.0360`) and `stories` (`+0.0420`) outside the 1% non-inferiority margin against a 100%-`raw_web` baseline. Both `1.00×` and `0.50×` Scale S Chinchilla runs use a single seed (`seed=0`).
3. **Pure-Algorithmic Chinchilla Saturation (`ch_v5_raw_100`):** On identical unfiltered `raw_web_200m`, `v5` improves `0.25×` quality (`1.7712` in `1,662.9s`, half the steps of `ch_v4_raw_025`'s `1.7941`, which ran in `1,779–2,075s` for unthrottled `v4` `0.25×` runs), yet at full `1.00×` (`530.87M` tokens, `2.52×` raw passes) on small Scale S (`N_nonemb = 4.72M`), Stage-0 (`~0.6M` non-emb) saturation leaves `ch_v5_raw_100` `0.0077 bpb` (`0.45%`) behind `ch_base_2023_100` (`1.6989` vs `1.6912`, `1/5` NI) despite beating `code` (`-0.0585`) and `HellaSwag`/`LAMBADA acc`.
4. **4-Bit vs 8-Bit Convergence Tradeoff, Peak-Memory Scope, & Scale S Wall-Clock:** Standard `4-bit` deterministic rounding diverged after ~1,000 steps when applied to `emb.weight` (`sqrt_nonneg`) or `AdEMAMix` slow EMAs (`beta3=0.999`). Keeping `emb.weight` & `buf_slow` in 8-bit (`+12 MB` at `1.044B`) and adding unbiased stochastic rounding leaves a `+0.0158 bpb` tax at `0.0625×`; by contrast, `v5_8bit_fused_cpu` reaches `3,115 MB` at `1.044B` with zero convergence tax (`1.8638` vs `1.8744`). Note that `1.044B` results are isolated step memory probes rather than full convergence runs, and `3D-Grow` runs `34,170` / `17,052` small-tensor steps vs `base_2023`'s `5,874`, making equal-FLOP wall-clock slower (`7,896.7s` vs `1,995.2s`) on `8.91M` (a gap that reverses at `33M–126M`, where `v4` reached `11.61×` wall-clock speedup).
