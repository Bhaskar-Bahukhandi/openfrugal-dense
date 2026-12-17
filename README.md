# Cutting LLM Pretraining Cost: `OpenFrugal-Dense v1` -> `v2` -> `v3 (3D-Grow)` -> `v4 (VRAM-Frugal)` -> `v5 (1B VRAM & Chinchilla 20.4D)` -> `v6 (Universal Llama-3/Qwen & Kaggle T4)`

[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35360122-blue)](https://doi.org/10.6084/m9.figshare.35360122) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) [![Hugging Face](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/BHASKARBAHUKHANDI/openfrugal-dense) [![Kaggle](https://img.shields.io/badge/Kaggle-Dataset-20BEFF)](https://www.kaggle.com/datasets/bhaskarbahukhandi/openfrugal-dense-v6)

*Updated 2026-12-17. Combines theoretical cost-stack analysis (`01–08`), **`OpenFrugal-Dense v1`** (`09–10`), **`OpenFrugal-Dense v2`** (2D Growth, [11_OPENFRUGAL_V2_GROW2D.md](11_OPENFRUGAL_V2_GROW2D.md)), **`OpenFrugal-Dense v3 (3D-Grow)`** ([12_OPENFRUGAL_V3_3DGROW.md](12_OPENFRUGAL_V3_3DGROW.md)), **`OpenFrugal-Dense v4 (VRAM-Frugal + Fast 3D-Grow)`** ([13_OPENFRUGAL_V4_VRAM_FRUGAL.md](13_OPENFRUGAL_V4_VRAM_FRUGAL.md)), the **Chinchilla `20.4D` Horizon Study** ([14_CHINCHILLA_HORIZON_STUDY.md](14_CHINCHILLA_HORIZON_STUDY.md)), **`OpenFrugal-Dense v5`** ([15_OPENFRUGAL_V5_CHINCHILLA_AND_1B_VRAM.md](15_OPENFRUGAL_V5_CHINCHILLA_AND_1B_VRAM.md)), **`OpenFrugal-Dense v6`** ([16_OPENFRUGAL_V6_UNIVERSAL_LLAMA_KAGGLE.md](16_OPENFRUGAL_V6_UNIVERSAL_LLAMA_KAGGLE.md)), and the **published preprint** ([DOI: 10.6084/m9.figshare.35360122](https://doi.org/10.6084/m9.figshare.35360122) / [paper/openfrugal_paper.tex](paper/openfrugal_paper.tex)) verified across **179 runs** (`173` local + `6` Kaggle, `failures=0`, `42/42` unit/integration tests passing, **0% extra final inference memory**, `state_dict_match == True`) on real `FineWeb` text with quality training across `8.91M`–`125.83M` GPT and single-seed `24.98M` Llama-3/Qwen Chinchilla `20D` (`2× T4`), a `1.10B` 25-step loss-descent sanity check, and peak-memory probes up to **`1.044B` (`<4.29 GB`)** and **`3.46B` (`<16 GB T4`)**.*

## Published Preprint & Public Releases
- **Preprint (Permanent DOI, Figshare):** https://doi.org/10.6084/m9.figshare.35360122
- **Code, Tests & LaTeX Source (GitHub):** https://github.com/Bhaskar-Bahukhandi/openfrugal-dense
- **Verified Results & Winning Checkpoint (Hugging Face):** https://huggingface.co/datasets/BHASKARBAHUKHANDI/openfrugal-dense
- **Public Reproduction Bundle (Kaggle):** https://www.kaggle.com/datasets/bhaskarbahukhandi/openfrugal-dense-v6

### Citation (BibTeX)
```bibtex
@misc{bahukhandi2026openfrugal,
  title={OpenFrugal-Dense: Zero-Inference-Overhead Pretraining Acceleration and Single-GPU Memory Scaling to 1B--3.5B Parameters via 3D Growth, Subspace 4-Bit Optimizer Transport, and Universal Llama-3/Qwen Expansion},
  author={Bahukhandi, Bhaskar},
  year={2026},
  publisher={Figshare},
  doi={10.6084/m9.figshare.35360122},
  url={https://doi.org/10.6084/m9.figshare.35360122}
}
```

## Manuscript & Publication Figures ([paper/](paper/README.md))
- **Preprint PDF (Figshare DOI) & LaTeX Source:** https://doi.org/10.6084/m9.figshare.35360122, [paper/openfrugal_paper.tex](paper/openfrugal_paper.tex), [paper/references.bib](paper/references.bib), [paper/README.md](paper/README.md) (Overleaf & `pdflatex`/`tectonic` ready).
- **Vector PDF + 300-DPI PNG Figures:** [paper/make_figures.py](paper/make_figures.py) -> [fig1_multiscale_compute.png](paper/figures/fig1_multiscale_compute.png), [fig2_vram_ceiling.png](paper/figures/fig2_vram_ceiling.png), [fig3_chinchilla_horizon.png](paper/figures/fig3_chinchilla_horizon.png), [fig4_ablations_ratchet.png](paper/figures/fig4_ablations_ratchet.png), [fig5_v5_1b_and_chinchilla.png](paper/figures/fig5_v5_1b_and_chinchilla.png), [fig6_v6_kaggle_llama_7b.png](paper/figures/fig6_v6_kaggle_llama_7b.png).
- **Static LaTeX Validator:** `.\.venv\Scripts\python.exe paper/check_latex.py` (checks balanced braces/environments, BibTeX keys, `\ref`/`\label` links, and figure files).

## `OpenFrugal-Dense v6`: Universal Llama-3/Qwen (`3.46B` on 16 GB T4 & `2.52×` / `2.15×` Chinchilla `20D`) ([16_OPENFRUGAL_V6_UNIVERSAL_LLAMA_KAGGLE.md](16_OPENFRUGAL_V6_UNIVERSAL_LLAMA_KAGGLE.md))

> [!IMPORTANT]
> **Verified on Kaggle GPUs (`NVIDIA Tesla T4`, 16 GB / 14.56 GiB usable, `2× T4` worker, `42/42` tests, `0%` final inference bloat):**
> - **Universal Llama-3/Qwen Architecture (`GQA + SwiGLU + Learned RMSNorm + Untied lm_head + QK-Norm`):** Exact function-preserving width/depth expansion (`< 5e-4` FP32 logit identity across `hadamard_zero`, `subspace_zero`, `hyperclone_antisym`; `0.0000` bpb drift across all 10 live Kaggle growth transitions) and full optimizer state transport (`lm_head.weight` & 1D norms in `CautiousAdamW`).
> - **`3.46B` Peak-Memory Probe Inside 16 GB T4 (vs `base_2023` OOM at `0.89B`):** `v5_8bit_fused_cpu` fits **`3.46B` actual parameters (`5.04B` config) at `10,183 MB` GPU VRAM** (`14,364 MB` RSS, >5 GB VRAM headroom) and `v5_4bit_fused_gpu` fits pure on-GPU at `12,458 MB` (where `v4_pure_gpu` OOMs at `3.46B`); a live 25-step FP16 loss-descent sanity check on `1.10B` (`1,097.16M` params) drops loss **`10.8024 -> 0.0023`** in **`4,075.5 MB` GPU VRAM**, and Linux `torch.compile` adds **`1.80×`** step speedup (`162.10 -> 90.08 ms`).
> - **Llama-3/Qwen `24.98M` Chinchilla `20D` Win ($F_C = 2.00 \times 10^{16}$ FLOPs, single-seed `seed=0`):** At full `1.00×` $F_C$, pure-algorithmic **`l_llama_v6_raw_100`** on identical `raw_web_200m` hits **`mean5 = 1.5862` bpb** vs `l_llama_base_2023_100` (**`1.6278`**), passing **`5/5` Holm-corrected non-inferiority ($\max p \le 0.0234$)** and slashing LAMBADA `1,843.2 -> 1,553.7` (taking `9,043.9s` vs `5,442.1s` uncompiled wall-clock); `l_llama_v6_bal_100` hits **`1.5724` bpb** (`HellaSwag 35.0%`, `4/5` Holm NI). At `0.50×` $F_C$, `bal_050` (`1.6089`) and `raw_050` (`1.6237`) underpin **`2.52×`** balanced and **`2.15×`** raw-web iso-mean5-BPB FLOP-savings estimates while running **`1.20×–1.21×` faster wall-clock (`4,510–4,529s`)**—though passing per-domain NI on `2/5` and `1/5` domains respectively—all at identical `555.7 MB` inference VRAM (`state_dict_match == True`).
> - **v6 Report, Config, Kaggle Outputs & Figure:** [16_OPENFRUGAL_V6_UNIVERSAL_LLAMA_KAGGLE.md](16_OPENFRUGAL_V6_UNIVERSAL_LLAMA_KAGGLE.md), [configs/openfrugal_v6_llama_universal.json](configs/openfrugal_v6_llama_universal.json), [v6_kaggle_vram_probe.json](results/kaggle_v6/mem_3b_7b/v6_kaggle_vram_probe.json), [v6_kaggle_chinchilla_summary.json](results/kaggle_v6/chinchilla_33m/v6_kaggle_chinchilla_summary.json), [fig6_v6_kaggle_llama_7b.png](paper/figures/fig6_v6_kaggle_llama_7b.png).

## `OpenFrugal-Dense v5`: `1.044B` Peak-Memory Probe Under 4.29 GB VRAM & Chinchilla `20.4D` Win ([15_OPENFRUGAL_V5_CHINCHILLA_AND_1B_VRAM.md](15_OPENFRUGAL_V5_CHINCHILLA_AND_1B_VRAM.md))

> [!IMPORTANT]
> **Verified on real hardware (`NVIDIA RTX 2050`, 4.29 GB physical VRAM, 16.59 GB system RAM, `0%` final inference bloat):**
> - **`1.044B` (`1,044.38M`) Peak-Memory Probe Strictly Under 4.29 GB Physical VRAM:** Hook-based Fused Backward Stepping (`0 B/param` persistent GPU grads) + Hybrid `4-bit-Muon-GRASP` fits **`1.044B` pure on-GPU in `3,730.4 MB`** (`5,003.2 MB` Host RSS, `10.80 s/step` — **`2.76×` faster** than `v4_pure_gpu`'s `5,863.9 MB` spill), while `v5_8bit_fused_cpu` fits at **`3,115.0 MB` GPU** (`5,001.2 MB` Host RSS, `10.34 s/step` — **`3.02×` faster** than `v4_cpu_offload` `4,721.8 MB`) with zero 4-bit quantization loss.
> - **Clean Chinchilla `20.4D` Quality & Downstream Win ($F_C = 5.60 \times 10^{15}$ FLOPs, single-seed `seed=0`):** Pairing `50/50` balanced `raw_web_200m + edu_mix_200m` streaming & balanced cooldown (`1.12×` passes over `476M` combined shards) with 2D-only `MuonMix`, 3-domain CPU `LAWA`, and Stage-0/1 `32k` batching pushes `ch_v5_win_100` to **`mean5 = 1.6787` bpb** — cleanly beating **`ch_base_2023_100` (`1.6912`, `1.23×` iso-mean5 FLOP savings)**, **`ch_v4_win_100` (`1.6976`)**, and **`ch_v1_full_100` (`1.7180`, `1.91×` savings over `v1`)**, hitting **`ARC-Easy = 36.6%`**, **`HellaSwag = 35.0%`** (highest across all runs), and identical `470 MB` inference VRAM (`state_dict_match == True`).
> - **v5 Report, Config, Code & Plots:** [15_OPENFRUGAL_V5_CHINCHILLA_AND_1B_VRAM.md](15_OPENFRUGAL_V5_CHINCHILLA_AND_1B_VRAM.md), [configs/openfrugal_v5_chinchilla_1b.json](configs/openfrugal_v5_chinchilla_1b.json), [openfrugal/v5_memory.py](openfrugal/v5_memory.py), [openfrugal/run_v5_breakthrough.py](openfrugal/run_v5_breakthrough.py), [results/openfrugal/v5_vram_and_cpu_ceiling.png](results/openfrugal/v5_vram_and_cpu_ceiling.png), [results/openfrugal/v5_chinchilla_breakthrough.png](results/openfrugal/v5_chinchilla_breakthrough.png).

## Chinchilla `20.4D` Horizon Study ([14_CHINCHILLA_HORIZON_STUDY.md](14_CHINCHILLA_HORIZON_STUDY.md))

> [!IMPORTANT]
> **Study at $F_C = 5.60\times 10^{15}$ FLOPs (`96.24M` single-epoch baseline tokens = `20.4 × N_nonemb` on Scale S `8.91M`; `ch_v4_win_100` makes `~2.4×` passes during smaller `3D-Grow` stages) using 210M+ fresh disjoint shards (`raw_web_200m`, `edu_mix_200m`, `anneal_mix_50m`):**
> - **34,170-Step Stability Proven:** `ch_v4_win_100` (`grad_70`, `559.84M` tokens) completed cleanly with `0.0000`–`+0.0001 bpb` growth drift, `0.0013 bpb` seed spread (`1.7777` vs `1.7790` at `0.25×`), **`mean5=1.6976`** (beating `ch_v1_full_100` `1.7180` across all 5 domains = **`1.44×` FLOP savings over `v1`**), and **`ARC-Easy = 36.8%`** (vs `34.0%` baseline / `34.8%` `v1`).
> - **Horizon Compression & Distribution Inversion Discovered Honestly:** On `edu_mix + anneal_mix`, aggressive academic annealing improved `edu` (`1.3621` vs `1.3998`) and `code` (`2.4086` vs `2.5303`) at `20.4D`, **but penalized `web` (`1.5806` vs `1.4945`) and `stories` (`1.4181` vs `1.3239`)** vs `ch_base_2023_100` (`1.6912`), while Stage-0 (`~0.6M` non-emb) capacity saturation compressed `3D-Grow` net speedup relative to under-trained `1.3D` runs (`14.16×` vs `base_2023`).
> - **Reproduce:** `.\.venv\Scripts\python.exe -m openfrugal.data --chinchilla200m` then `.\.venv\Scripts\python.exe -m openfrugal.run_v5_chinchilla --phase all`.

---

## `OpenFrugal-Dense v4 (VRAM-Frugal + Fast 3D-Grow)` Headline Results ([13_OPENFRUGAL_V4_VRAM_FRUGAL.md](13_OPENFRUGAL_V4_VRAM_FRUGAL.md))

> [!IMPORTANT]
> **Measured on real hardware (`NVIDIA RTX 2050`, 4.29 GB VRAM, 5 held-out domains, 0% extra final inference VRAM):**
> - **Fits `650.12M` Parameters Inside 4.29 GB Physical VRAM:** BF16 weights + IEEE-754 Stochastic Rounding + blockwise 8-bit `float32`-scale (`block_size=128`) optimizer states + Exact Chunked Cross-Entropy + Stage-Adaptive `grad_ckpt` (`>=50M`) train **`520.09M` at `2,935 MB`** (`3.53×` less VRAM than `base_2023`'s `10,352 MB` spill) and **`650.12M` at `3,776 MB` pure GPU / `3,007 MB` CPU offload** (where `base_2023` OOMs).
> - **Scale XL (`125.83M`, GPT-2 Small class) Breakthrough:** Beats `xl_base_2023` (`mean5=2.9017`, `642.9s`, `3,062 MB`) at **`1/16×` FLOPs** (`2.8826` in **`55.4s`**) = **`11.61×` measured BF16 wall-clock speedup** (**`22.5×` vs FP32 wall-clock**; **`>16×` / `~17.0×` BF16 FLOPs**), while `1×` `xl_v4_full_100` reaches **`mean5=1.8108`** (`ARC 32.6%`, `HS 31.4%`, `LAM 10,939 ppl`, `5/5` TOST) at just **`1,222 MB` training VRAM** (`2.50×` lower than baseline) and **`1,196 MB` identical inference VRAM**.
> - **Scale L (`33.55M`) Speed & Quality Win Over `v3`:** `l_v4_full_100` hits **`mean5=1.7372`** in **`830.0s`** (`31%` faster real wall-clock than `v3`'s `1,203.3s` and `-0.0062 bpb` better) at `1,244 MB` VRAM; `l_v4_full_0125` beats `l_base_2023` (`2.1285` vs `2.3971`) in **`104.9s` vs `811.4s`** (**`7.73×` BF16 / `15.0×` vs FP32 wall-clock**).

### Quick Start (`OpenFrugal-Dense v4`)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_openfrugal.py tests/test_grow2d.py tests/test_v3.py tests/test_sampled_head.py tests/test_v4_frugal.py -v
.\.venv\Scripts\python.exe -m openfrugal.run_v4_frugal --phase all
.\.venv\Scripts\python.exe -m openfrugal.scale_fit
```
- **v4 Report, Config, Code & Plot:** [13_OPENFRUGAL_V4_VRAM_FRUGAL.md](13_OPENFRUGAL_V4_VRAM_FRUGAL.md), [configs/openfrugal_v4_frugal3d.json](configs/openfrugal_v4_frugal3d.json), [openfrugal/v4_memory.py](openfrugal/v4_memory.py), [openfrugal/run_v4_frugal.py](openfrugal/run_v4_frugal.py), [results/openfrugal/v4_vram_and_speed.png](results/openfrugal/v4_vram_and_speed.png).

---

## `OpenFrugal-Dense v3 (3D-Grow)` Headline Results ([12_OPENFRUGAL_V3_3DGROW.md](12_OPENFRUGAL_V3_3DGROW.md))

> [!IMPORTANT]
> **Measured on real hardware (`NVIDIA RTX 2050`, 5 held-out domains, 0% extra final inference VRAM):**
> - **Iso-Quality Pure BF16 FLOP Savings vs `baseline_2023`:** **`15.36×`** (`>16.0×` self-curated) at Scale S (`8.91M`), **`14.67×`** (`13.17×` self) at Scale M (`20.45M`), and **`12.91×`** (`12.25×` self) at Scale L (`33.55M`) — **4.1×–5.3× faster than `v1`** and **1.8×–2.7× faster than `v2`**, passing **5/5 TOST non-inferiority** on every domain!
> - **Combined with Measured `FP32 -> BF16` Hardware Gain (`1.94×`):** **`23.8×–>31.0×` measured single-GPU speedup** over an FP32 2023 dense baseline (all while deploying a **100% identical dense checkpoint**: `469 / 542–546 / 628–629 MB` inference VRAM).
> - **Scale L (`33.55M`, equal `2.00e+15` FLOPs) Leap:** `mean5` bpb **`2.3971 -> 1.7434`** (`v3_full`) / **`1.7555`** (`v3_self`), `ARC-Easy` **`25.6% -> 35.4%`**, `HellaSwag` **`25.2% -> 30.0%`** (`32.0%` at Scale M), `LAMBADA` perplexity **`1,171,720.6 -> 5,265.4`** (**222.5× reduction**, exact-match `0.0% -> 6.4%`).

### Quick Start (`OpenFrugal-Dense v1 / v2 / v3`)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_openfrugal.py tests/test_grow2d.py tests/test_v3.py tests/test_sampled_head.py -v
.\.venv\Scripts\python.exe -m openfrugal.data
.\.venv\Scripts\python.exe -m openfrugal.run_experiments --phase all
.\.venv\Scripts\python.exe -m openfrugal.run_v2_grow2d --phase all
.\.venv\Scripts\python.exe -m openfrugal.run_v3_breakthrough --phase s_v3_sweep
.\.venv\Scripts\python.exe -m openfrugal.run_v3_breakthrough --phase m_v3
.\.venv\Scripts\python.exe -m openfrugal.run_v3_breakthrough --phase l_v3
.\.venv\Scripts\python.exe -m openfrugal.run_v3_breakthrough --phase eval_v3
.\.venv\Scripts\python.exe -m openfrugal.scale_fit
```
- **v3 (`3D-Grow`) Report, Code & Plot:** [12_OPENFRUGAL_V3_3DGROW.md](12_OPENFRUGAL_V3_3DGROW.md), [configs/openfrugal_v3_3dgrow.json](configs/openfrugal_v3_3dgrow.json), [openfrugal/sampled_head.py](openfrugal/sampled_head.py), [openfrugal/v3_modules.py](openfrugal/v3_modules.py), [openfrugal/run_v3_breakthrough.py](openfrugal/run_v3_breakthrough.py), [results/openfrugal/v3_scaling_curves.png](results/openfrugal/v3_scaling_curves.png).

---

## `OpenFrugal-Dense v2` Headline Results ([11_OPENFRUGAL_V2_GROW2D.md](11_OPENFRUGAL_V2_GROW2D.md))

> [!IMPORTANT]
> **Verified on real hardware (`NVIDIA RTX 2050`, 5 held-out domains, 0% extra final inference VRAM):**
> - **Scales UP with Model Size (identical BF16 FLOPs vs `base_2023`):** **`5.01x–5.34x`** at Scale S (`8.91M`), **`6.10x–6.18x`** at Scale M (`20.45M`), and **`6.20x–6.39x`** at Scale L (`33.55M`) — **more than `2.1x` additional FLOP savings directly on top of `OpenFrugal-Dense v1`**, passing **5/5 TOST non-inferiority** across all domains!
> - **Combined with Measured `FP32 -> BF16` Hardware Gain (`1.94x`):** **`9.7x–12.4x` measured single-GPU speedup** over an FP32 2023 dense baseline (projected **`~15–35x`** on H100/B200 with FP8/NVFP4 + `torch.compile` + `DiLoCo`), while deploying a **100% identical dense checkpoint** (`469 / 546 / 629 MB` inference VRAM).
> - **Quality & Downstream Leap at Scale L (`33.55M`, equal `2.00e+15` FLOPs):** `mean5` bpb **`2.3971 -> 1.8184`** (`l_v2_self_100`) / **`1.8202`** (`l_v2_df_100`), `ARC-Easy` **`25.6% -> 33.0%`**, `HellaSwag` **`25.2% -> 29.8%`**, `LAMBADA` perplexity **`1,171,720.6 -> 8,580.1`** (**136.6× reduction**).

### Quick Start (`OpenFrugal-Dense v1 & v2`)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_openfrugal.py tests/test_grow2d.py -v
.\.venv\Scripts\python.exe -m openfrugal.data
.\.venv\Scripts\python.exe -m openfrugal.run_experiments --phase all
.\.venv\Scripts\python.exe -m openfrugal.run_v2_grow2d --phase all
.\.venv\Scripts\python.exe -m openfrugal.scale_fit
```
- **v2 Breakthrough & Config:** [11_OPENFRUGAL_V2_GROW2D.md](11_OPENFRUGAL_V2_GROW2D.md), [configs/openfrugal_v2_grow2d.json](configs/openfrugal_v2_grow2d.json), [openfrugal/grow2d.py](openfrugal/grow2d.py), [openfrugal/run_v2_grow2d.py](openfrugal/run_v2_grow2d.py), [results/openfrugal/v2_scaling_curves.png](results/openfrugal/v2_scaling_curves.png).

---

## `OpenFrugal-Dense v1` Headline Results ([09_OPENFRUGAL_RECIPE.md](09_OPENFRUGAL_RECIPE.md), [10_SCALING_AND_BENCHMARKS.md](10_SCALING_AND_BENCHMARKS.md))

> **Baseline Recipe before v2 2D-Growth (`NVIDIA RTX 2050`, 5 held-out domains, 0% extra final inference memory):**
> - **100% Strict Drop-In Parity:** `state_dict_match == True`, `0%` extra final inference VRAM (`469 / 546 / 629 MB` at S/M/L), and matching inference throughput (`0.49 vs 0.50`, `0.26–0.27 vs 0.26`, `0.19–0.20 vs 0.19 MB/s`).
> - **Iso-Quality FLOP Savings (identical BF16):** **`2.73x / 2.58x`** at Scale S (`8.91M`, `2.93x` vs `1x–4x` baseline curve), **`2.58x / 2.39x`** at Scale M (`20.45M`), and **`2.26x / 2.32x`** at Scale L (`33.55M`), passing **5/5 TOST non-inferiority** on `val_web`, `val_edu`, `val_wiki`, `val_code`, and `val_stories`.
> - **Combined with Measured `FP32 -> BF16` Hardware Gain (`1.94x`):** **`4.4x–5.7x`** measured single-GPU speedup over an FP32 dense baseline (and **`~5–18x`** projected with H100/B200 FP8/NVFP4 + `torch.compile` + `DiLoCo` spot training).
> - **Downstream & Perplexity Gains at Scale L (`33.55M`):** `mean5` bpb `2.3971 -> 1.9564` (`self`) / `1.9585` (`full`), `ARC-Easy` `25.6% -> 32.0%`, `HellaSwag` `25.2% -> 31.0%`, `LAMBADA` perplexity `1,171,720.6 -> 19,954.4` (~59× reduction).

### Quick Start (`OpenFrugal-Dense v1`)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_openfrugal.py -v
.\.venv\Scripts\python.exe -m openfrugal.data
.\.venv\Scripts\python.exe -m openfrugal.run_experiments --phase all
.\.venv\Scripts\python.exe -m openfrugal.scale_fit
```
- **Recipe & Configs:** [09_OPENFRUGAL_RECIPE.md](09_OPENFRUGAL_RECIPE.md), [configs/openfrugal_v1_self_curated.json](configs/openfrugal_v1_self_curated.json), [configs/openfrugal_v1_full.json](configs/openfrugal_v1_full.json), [configs/openfrugal_hopper_fp8.json](configs/openfrugal_hopper_fp8.json), [configs/openfrugal_diloco_spot.json](configs/openfrugal_diloco_spot.json).
- **Scaling & Benchmarks:** [10_SCALING_AND_BENCHMARKS.md](10_SCALING_AND_BENCHMARKS.md), [results/openfrugal/scaling_curves.png](results/openfrugal/scaling_curves.png), [results/openfrugal/ratchet_ablation.png](results/openfrugal/ratchet_ablation.png).

---

## Original Literature & Cost-Stack Research Summary (`01–08`)

> [!IMPORTANT]
> **100× cheaper is plausible only compared with a ≈2023 dense recipe, and never with literally 0% trade-offs.**
> - **With zero extra final inference memory (dense-only):** stacking ~12–13 dense-compatible levers yields a median **~62–151×** total cost cut (**~37–80×** in pure FLOPs) vs a 2023 dense recipe, and **~11–18×** (**~9–14×** in FLOPs) vs a 2025/26 frontier dense recipe (`0%` chance of ≥100× over frontier).
> - **If higher inference VRAM (MoE) is allowed:** median **~71–178×** vs a 2023 recipe, and **~5–8×** vs a DeepSeek-V3-class recipe.
> - **"0% drawbacks, not in the slightest"** is not achieved by any known formula: every lever trades away something (inference memory for MoE, narrow/fragile subwords for small-vocab SuperBPE, hardware constraints for NVFP4, or distribution skew for aggressive filtering). What *is* testable is **no statistically detectable regression within a pre-registered margin** ([04_VALIDATION_PROTOCOL.md](04_VALIDATION_PROTOCOL.md)).

## Stacked Cost Comparison ([cost_stack_model.py](cost_stack_model.py))

| Regime & Baseline | α = 0.85 (realistic) | α = 0.70 (conservative) | FLOPs-only (α = 0.85) |
|---|---:|---:|---:|
| **Dense-only (0 extra VRAM)** vs 2023 dense | **151.4×** | **62.4×** | **80.0×** |
| **Dense-only (0 extra VRAM)** vs 2025/26 frontier dense | **18.1×** | **10.9×** | **13.6×** |
| **MoE allowed** vs 2023 dense | 177.7× | 71.2× | — |
| **MoE allowed** vs 2025 DeepSeek-V3-class | 7.6× | 5.3× | — |

## What actually worked in our local RTX 2050 lab ([07_EXPERIMENT_RESULTS.md](07_EXPERIMENT_RESULTS.md))

We tested **14 zero-extra-inference-memory methods** fairly (tuned LRs, exact FLOP accounting, programmatic `state_dict_match == True`) at `4.72M`–`14.16M` non-embedding parameters on TinyStories, plus a fixed-vocab (`V=1024`) **SuperBPE vs standard BPE** run:

- **Clear winners (v1):** **`muon`** (`1.1911` vs `1.4777 bpb` AdamW baseline at `4.72M`) and **Sequence Length Warmup (`slw`)** (`1.4263 bpb`). Stacked (`muon,slw`), they reached **`1.1760 bpb`**, delivering a **`2.20×`** post-cooldown iso-quality FLOP savings at `4.72M` and **`2.14×`** at `14.16M` (`3×` scale).
- **New v2 champion ([08_NEW_FORMULAS.md](08_NEW_FORMULAS.md)):** testing 8 improved equations directly on top of `muon,slw` produced **`muon,slw,normuon,cwd,split_qkv`** (split $Q/K/V$ orthogonalization + Frobenius-preserved row-RMS equalization + cautious weight decay), hitting **`1.1586 bpb`** (`1.1633` seed 1) and boosting post-cooldown iso-quality FLOP savings to **`2.32×`** vs AdamW at `4.72M` (**`2.28×`** at `14.16M`), while `grow_smooth` (`1.1725 bpb`) also nudged past `muon,slw`.
- **Nearly tied:** **`grow`** (depth stacking) hit `1.4810 bpb` (`-0.0033` vs baseline, slightly better tail `p90`).
- **What regressed at this small scale under honest FLOP accounting:** `ema` (`-0.017 bpb`), `rholoss` (`-0.063 bpb`, 9% proxy FLOPs), `deepsup` (`-0.078 bpb`), `moe_collapse` (`-0.128 bpb`, collapse shock `1.810 -> 2.164`), `factor` (`-0.249 bpb`, lossless `0.00e+00` merge drift), `extrap` (`-0.353 bpb`), `selbp` (`-0.383 bpb`), `layerdrop` (`-0.412 bpb`), `patch2` (`-0.520 bpb`), `patch_prog` (`-1.108 bpb`), and from Round 2: `ns3`, `hybrid_patch`, `moe_kd`, `multirate`.
- **SuperBPE (`V=1024`):** cut tokens by **8.4%** and sped up inference throughput **1.09×** at identical VRAM, but cost `+0.019 bpb` clean and `+0.146 bpb` under uppercase lines because `V=1024` starves subword capacity.

## Documents & Lab Scripts

1. [01_TECHNIQUE_CATALOG.md](01_TECHNIQUE_CATALOG.md): literature catalog (including MoE & systems levers) with catches.
2. [02_COST_STACK_ANALYSIS.md](02_COST_STACK_ANALYSIS.md): why gains overlap (`α < 1`) and initial MoE Monte-Carlo analysis.
3. [03_PROPOSED_RECIPE.md](03_PROPOSED_RECIPE.md): "Frugal Pretraining Stack" gated architecture and starter open-source codebases.
4. [04_VALIDATION_PROTOCOL.md](04_VALIDATION_PROTOCOL.md): pre-registered equivalence tests, scaling checks, and full-cost accounting.
5. [05_SOURCES.md](05_SOURCES.md): papers and repositories (including dense-compatible references).
6. [06_DENSE_COMPATIBLE_IDEAS.md](06_DENSE_COMPATIBLE_IDEAS.md): deep dive on **zero-extra-final-memory** & asymmetric train-time capacity methods, plus moonshots.
7. [07_EXPERIMENT_RESULTS.md](07_EXPERIMENT_RESULTS.md): v1 experimental tables, diagnostics, caveats, and reproduction commands.
8. [08_NEW_FORMULAS.md](08_NEW_FORMULAS.md): 8 improved mathematical training formulas (`normuon,cwd,split_qkv` v2 champion, `grow_smooth`, `moe_kd`, `hybrid_patch`, etc.) and Round 1–3 scoreboard.
9. [cost_stack_model.py](cost_stack_model.py): Monte-Carlo calculator (`.\.venv\Scripts\python.exe cost_stack_model.py`).
10. Lab suite: [lab.py](lab/lab.py), [run_suite.py](lab/run_suite.py), [run_formulas.py](lab/run_formulas.py), [bpe_vs_superbpe.py](lab/bpe_vs_superbpe.py), [analyze.py](lab/analyze.py).
