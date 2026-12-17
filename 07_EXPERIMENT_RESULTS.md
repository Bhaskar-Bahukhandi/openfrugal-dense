# 07 — Local GPU Experiment Results (RTX 2050 Test Bench)

All experiments below were executed locally on an **NVIDIA GeForce RTX 2050** (4 GB VRAM, `bfloat16` autocast) on `TinyStoriesV2` (`data/tinystories_train300m.txt` split into 20 MB prefix for proxy pretraining + 280 MB main training pool; evaluated on `data/tinystories_valid.txt`).

> [!IMPORTANT]
> **Zero-extra-inference-memory verification:** Across all **29 runs** in `lab/results/` (`4,718,592` non-embedding parameters at width `256` and `14,155,776` at width `384`), `lab/analyze.py` verified `state_dict_match == True`, exact parameter-count equality to the baseline, and zero `NaN`/`inf` losses. All FLOP counts include train-time overhead (Newton–Schulz iterations, factorized matmuls, proxy scoring + training, router/auxiliary heads, and patch projection heads).

---

## Stage 1 — Fair Learning-Rate Tuning (`F = 1.00e+14` FLOPs)

Before comparing methods, both AdamW and Muon were tuned on the same `4.72M` non-embedding parameter baseline (`d=256, L=6, H=4, seq=256`).

| Run | Optimizer | LR | Final bpb | Final p90 | Train (s) |
|---|---|---:|---:|---:|---:|
| `s1_adam_1e3` | adamw | 0.001 | 1.7768 | 2.1340 | 55.2 |
| `s1_adam_3e3` | adamw | 0.003 | **1.7580** | 2.1241 | 57.2 |
| `s1_adam_6e3` | adamw | 0.006 | 1.8201 | 2.1791 | 60.3 |
| `s1_adam_1e2` | adamw | 0.01 | 2.1559 | 2.5257 | 51.3 |
| `s1_muon_015` | muon | 0.015 | 1.3569 | 1.6831 | 51.3 |
| `s1_muon_030` | muon | 0.03 | **1.3111** | 1.6416 | 58.1 |

Chosen LRs: `best_adam_lr = 0.003`, `best_muon_lr = 0.03` (embedding LR capped at `0.003` for Muon). Because `s1_adam_6e3` took `60.3s > 60s`, `run_suite.py` automatically scaled `F2 = 1.50e+14` and `F4 = 3.00e+14`.

---

## Stage 2 — 14-Method Controlled Screen (`F = 1.50e+14` FLOPs, `4.72M` non-emb params)

Sorted from lowest (best) `final_bpb` to highest. `Delta bpb = baseline_bpb - method_bpb` (positive = better).

| Method | Final bpb | Delta bpb | Final p90 | Delta p90 | Curve Cross* | Train (s) | Peak VRAM (MB) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`muon`** | **1.1911** | **+0.2865** | **1.5144** | **-0.2956** | **>1.97x\*** | 78.5 | 1934 | — |
| **`slw`** | **1.4263** | **+0.0514** | **1.7516** | **-0.0584** | **>1.11x\*** | 76.4 | 1953 | — |
| `baseline` | 1.4777 | +0.0000 | 1.8100 | +0.0000 | 1.00x (ref) | 79.7 | 1953 | — |
| `grow` | 1.4810 | -0.0033 | 1.8030 | -0.0069 | <1.00x | 83.7 | 1953 | `grow@1.926` |
| `ema` | 1.4946 | -0.0170 | 1.8250 | +0.0150 | <1.00x | 76.0 | 1973 | — |
| `rholoss` | 1.5410 | -0.0634 | 1.8887 | +0.0787 | <1.00x | 87.7 | 1956 | `proxy_flops=9.0%` |
| `deepsup` | 1.5552 | -0.0776 | 1.8890 | +0.0790 | <1.00x | 77.1 | 1970 | — |
| `moe_collapse` | 1.6057 | -0.1280 | 1.9629 | +0.1530 | <1.00x | 97.9 | 2254 | `collapse 1.810->2.164` |
| `factor` | 1.7269 | -0.2492 | 2.0800 | +0.2700 | <1.00x | 81.2 | 1984 | `merge_diff=0.00e+00` |
| `extrap` | 1.8305 | -0.3528 | 2.1961 | +0.3861 | <1.00x | 82.5 | 1993 | — |
| `selbp` | 1.8608 | -0.3831 | 2.1403 | +0.3303 | <1.00x | 75.3 | 1954 | 177 vs 295 steps |
| `layerdrop` | 1.8901 | -0.4124 | 2.2608 | +0.4508 | <1.00x | 79.6 | 1953 | — |
| `patch2` | 1.9981 | -0.5204 | 2.3785 | +0.5685 | <1.00x | 78.5 | 1956 | `patch_sw@5.665` |
| `patch_prog` | 2.5859 | -1.1082 | 2.9262 | +1.1162 | <1.00x | 82.2 | 1958 | `patch_sw@5.216` |

\*`Curve Cross` compares mid-training *pre-cooldown* curve points against the baseline's *post-cooldown* `final_bpb` (conservative).

```
Stage 2 Delta bpb vs Tuned AdamW Baseline (positive = better)
muon         | ++++++++++++++++++++++++++++ (+0.2865)
slw          | +++++                        (+0.0514)
baseline     |                              ( 0.0000)
grow         |                              (-0.0033)
ema          | -                            (-0.0170)
rholoss      | ------                       (-0.0634)
deepsup      | -------                      (-0.0776)
moe_collapse | ------------                 (-0.1280)
factor       | ------------------------     (-0.2492)
extrap       | ----------------------------------- (-0.3528)
selbp        | -------------------------------------- (-0.3831)
layerdrop    | ----------------------------------------- (-0.4124)
patch2       | ---------------------------------------------------- (-0.5204)
patch_prog   | <off chart: -1.1082>
```

### Key diagnostic lessons from what failed (and what won)
- **Why `muon` and `slw` won:** `muon` flattened skewed gradient directions on 2-D hidden matrices for negligible overhead; `slw` stabilized early steps (298 vs 295 steps) and improved both mean and tail (`p90`) loss.
- **Why `grow` tied:** Half-depth pretraining let it take `367` steps vs `295` for the same FLOPs and slightly improved `p90` (`-0.0069`), nearly breaking even despite resetting optimizer momentum at growth.
- **Why `moe_collapse` lost (`-0.1280 bpb`):** Even with a ramped attraction penalty from 50% to 70% of training, collapsing 4 specialized experts into their usage-weighted mean caused an immediate loss shock (`1.810 -> 2.164 bpb`) that the remaining 30% cooldown could not fully recover without knowledge distillation.
- **Why `factor` lost (`-0.2492 bpb`):** The algebraic merge was exact (`merge_max_abs_diff = 0.00e+00`), and it only lost 4 steps (`291` vs `295`, ~1.4% FLOP overhead), so the regression came mainly from AdamW/weight-decay dynamics on the `A @ B` product parameterization rather than lost steps.
- **Why `patch2` / `patch_prog` lost badly (`-0.52` / `-1.11 bpb`):** During patch mode, the network learns patch-to-patch prediction (`patch_sw@5.665` / `5.216` when evaluated at `K=1`), leaving too few `K=1` recovery steps over a 280-step run. (In Shao et al. 2024, runs span billions of tokens and hundreds of thousands of steps.)
- **Why `selbp`, `rholoss`, `layerdrop`, `extrap`, `ema` lost here:** `selbp` spent a 2× forward pool and only took `177` gradient steps vs `295`; `rholoss` spent `9.0%` of total FLOPs on its proxies on already-clean TinyStories; `layerdrop` starved a shallow 6-layer model; `extrap` (every 40 steps) and `ema` disrupted or lagged a short 295-step WSD decay.

---

## Stage 3 — Stacking & Empirical Overlap (`muon,slw` at `F2 = 1.50e+14`)

Only `muon` and `slw` met the Stage-3 gate (`delta_bpb >= +0.008` and `delta_p90 <= 0.0`).

| Run | Method | FLOPs | Seed | Final bpb | Final p90 | Train (s) |
|---|---|---:|---:|---:|---:|---:|
| `s2_baseline` | `baseline` | 1.50e+14 | 0 | 1.4777 | 1.8100 | 79.7 |
| `s3_base_seed1` | `baseline` | 1.50e+14 | 1 | 1.4501 | 1.7614 | 76.3 |
| `s3_stack_100` | `muon,slw` | 1.50e+14 | 0 | **1.1760** | **1.4968** | 79.6 |
| `s3_stack_seed1` | `muon,slw` | 1.50e+14 | 1 | **1.1829** | **1.4987** | 84.9 |
| `s3_stack_050` | `muon,slw` | 7.50e+13 | 0 | **1.4015** | **1.7293** | 37.2 |
| `s3_stack_025` | `muon,slw` | 3.75e+13 | 0 | 1.9653 | 2.3508 | 18.7 |

- **Run-to-run noise:** Baseline 2-seed spread was `0.0276 bpb` (`1.4777` vs `1.4501`); `muon,slw` spread was `0.0069 bpb` (`1.1760` vs `1.1829`).
- **True post-cooldown iso-quality FLOP multiplier:** `s3_stack_050` (`7.50e+13` FLOPs) already beats both baseline seeds (`1.4015` vs `1.4777` / `1.4501`). Log-FLOP interpolation vs `s2_baseline` gives **`2.20×`** FLOP savings.
- **Overlap note:** Using the conservative pre-cooldown curve crossings (`1.97× * 1.11× = 2.19×`) gives an apparent `alpha = 1.00`, but notice the actual `bpb` drop: `slw` gave `-0.0514 bpb` over AdamW, yet adding `slw` on top of `muon` gave `-0.0151 bpb` (`1.1911 -> 1.1760`). That confirms partial overlap between stability curricula (`slw`) and better-conditioned optimizers (`muon`).

---

## Stage 4 — 3× Scale Transfer (`d=384, L=8, H=6`, `14.16M` non-emb params, `F4 = 3.00e+14`)

| Run | Method | FLOPs | Final bpb | Delta vs `s4_base` | Final p90 | Train (s) |
|---|---|---:|---:|---:|---:|---:|
| `s4_base_100` | `baseline` | 3.00e+14 | 1.7494 | +0.0000 | 2.1212 | 122.8 |
| `s4_stack_100` | `muon,slw` | 3.00e+14 | **1.2442** | **+0.5052** | **1.5553** | 243.0* |
| `s4_stack_050` | `muon,slw` | 1.50e+14 | **1.6606** | **+0.0888** | **2.0242** | 62.9 |
| `s4_stack_025` | `muon,slw` | 7.50e+13 | 2.5975 | -0.8481 | 2.9435 | 31.1 |

\*`s4_stack_100` experienced wall-clock slowdown (likely 35W laptop GPU thermal/power throttling or WDDM contention; `s4_stack_050` ran in `62.9s`, matching ~`125s` at full budget).

At `14.16M` parameters, the post-cooldown iso-quality FLOP multiplier is **`2.14×`**, holding steady vs `2.20×` at `4.72M`.

---

## Stage 5 — Bonus Tokenizer Experiment: Standard BPE vs SuperBPE (`V = 1024`, `1.20e+14` FLOPs)

Both tokenizers were trained on the first 150 KB of `tinystories_train300m.txt` and tested lossless round-trip decoding on `tinystories_valid.txt`. Both models have the exact same architecture (`d=256, L=6, V=1024`, `state_dict_match == True`).

| Tokenizer | Bytes/Token | Clean bpb | Double-Space bpb | Typo-Swap bpb | Upper-20% bpb | Inf MB/s |
|---|---:|---:|---:|---:|---:|---:|
| `std_bpe` | 3.237 | **1.0816** | **2.7678** | **1.2584** | **3.1491** | 0.59 |
| `super_bpe` | **3.535** | 1.1004 | 2.7747 | 1.2767 | 3.2948 | **0.65** |

- **What won:** SuperBPE cut token count by **8.4%** and raised inference throughput by **1.09×** at identical VRAM.
- **What regressed (honest drawback):** At a tiny `V = 1024` vocabulary, dedicating half the merges (384 merges) to multi-word superwords starved subword capacity, hurting clean `bpb` slightly (`+0.0188 bpb`) and making the model more brittle to uppercase lines (`+0.1457 bpb`) and typos (`+0.0183 bpb`). At large vocabularies (`V = 200k` in Liu et al. 2025), subwords are much less starved, which is why SuperBPE needs a large `V` to pay off.

---

## Caveats & How to Keep Experimenting

1. **Scale caveat:** `4.72M`–`14.16M` parameters on TinyStories cannot prove frontier-scale transfer. As `Wen et al. (2025)` showed, Muon's speedup over well-tuned AdamW shrank from `1.4×` at `0.1B` to `1.1×` at `1.2B`; conversely, methods that failed in 295-step runs (`patch2`, `rholoss`, `layerdrop`, `SuperBPE` at `V=200k`) often need deeper models, larger vocabularies, noisier web data, or much longer step horizons to show gains.
2. **Re-run or extend locally:**
```powershell
.\.venv\Scripts\python.exe lab/analyze.py
.\.venv\Scripts\python.exe lab/lab.py --name custom_test --method muon,slw,grow --flops 1.5e14
.\.venv\Scripts\python.exe lab/run_suite.py --stage all
.\.venv\Scripts\python.exe lab/bpe_vs_superbpe.py
```
