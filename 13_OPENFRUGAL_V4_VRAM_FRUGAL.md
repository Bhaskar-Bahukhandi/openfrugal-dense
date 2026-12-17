# 13 — `OpenFrugal-Dense v4`: VRAM-Frugal + Fast `3D-Grow` (`33.55M -> 650.12M` on 4 GB VRAM)

*Implemented in [openfrugal/v4_memory.py](openfrugal/v4_memory.py), [openfrugal/optim.py](openfrugal/optim.py), [openfrugal/model.py](openfrugal/model.py), [openfrugal/sampled_head.py](openfrugal/sampled_head.py), [openfrugal/grow2d.py](openfrugal/grow2d.py), [openfrugal/train.py](openfrugal/train.py), [openfrugal/run_v4_frugal.py](openfrugal/run_v4_frugal.py), and [configs/openfrugal_v4_frugal3d.json](configs/openfrugal_v4_frugal3d.json). Verified across **15 new v4 runs** (**150 total verified runs** in `scale_fit`, `failures=0`, **31/31 pytest checks passing**, **`state_dict_match == True`**, and **0% extra final inference memory or latency**).*

---

## 1. What `v4` Solves Beyond `v3`

`OpenFrugal-Dense v3 (3D-Grow)` cut compute FLOPs by `12.3×–>16×`, yet had two practical bottlenecks:
1. **Stage-2 Peak Training VRAM:** Storing FP32 master weights, FP32 AdamW/PolarNorMuon optimizer states, full-sequence activations, and `(B*T, V)` logits kept training capped well below 4.29 GB (`base_2023` spilled to system RAM at `268.44M` and OOMed at `650.12M`).
2. **Real Wall-Clock Overhead (`1,203.3s` at Scale L):** Running 5× more token steps on small early matrices suffered from per-step `torch.unique` / `torch.full` allocations in `UnbiasedSampledHead`, unbatched Polar Express calls, and uncached RoPE trig recomputations.

`OpenFrugal-Dense v4` eliminates both bottlenecks simultaneously without sacrificing quality:
1. **Exact IEEE-754 BF16 Stochastic Rounding (`fp32_to_bf16_sr`, `add_bf16_sr_`):** Eliminates FP32 master weight copies (`4 → 2 B/param`) while breaking BF16 round-to-nearest-even (RTN) gradient stalling via bit-level 16-bit uniform ULP rounding.
2. **Blockwise 8-Bit Optimizer State Quantization (`QuantizedState8bit`, `block_size=128`, `float32` scales):**
   - Signed INT8 (`±127`) for `PolarNorMuon` momentum `buf` and `CautiousAdamW` first moment `exp_avg`.
   - Sqrt-compressed UINT8 (`[0, 255]` on $\sqrt{v_t}$) for `CautiousAdamW` second moment `exp_avg_sq`.
   - **Critical Discovery (FP16 Scale Underflow Bug & Fix):** Storing per-block scales in `float16` (min normal $6.1\times 10^{-5}$) caused **23.5% relative quantization error** on rare-token embedding second moments ($v_t \approx 2.5\times 10^{-11}$) and `+0.0194 bpb` regression (`1.8579 → 1.8773`). Switching block scales to **`float32`** with `block_size=128` eliminated cross-token block mixing and dropped tiny-gradient error to **`< 1.0%`**, completely restoring quality (`1.8611 bpb` in FP32, **`1.8583 bpb`** with BF16-SR).
   - **Optional Pinned CPU Offload (`opt_cpu_offload=True`):** Streams 8-bit states from pinned CPU RAM for `>520M` models inside 4.29 GB physical VRAM.
3. **Exact Chunked Cross-Entropy (`ChunkedCrossEntropy`):** Computes Stage-2 exact softmax loss & gradients in `1,024`-token chunks (`< 1e-5` forward, `< 1e-4` grad parity) so `(B*T, V)` logit matrices never materialize in VRAM.
4. **Stage-Adaptive Activation Checkpointing (`grad_ckpt_min_params=50_000_000`):** Keeps Stage 0/1 (`d/2, L/2`, `d/2, L`) and small/medium/L models (`<= 33.55M`) running at full speed without recomputation overhead, while automatically activating `torch.utils.checkpoint` once a model crosses `50M` parameters (e.g., Stage 2 of `125.83M`–`650.12M`).
5. **Vectorized Execution Speedups:** Shape-bucketed batched `PolarNorMuon` (`max_bucket_elems = 8.39M`), cached RoPE `cos/sin` tables, and a zero-allocation ring-buffer + bitmask sampler in `UnbiasedSampledHead`.

---

## 2. Measured Peak Training VRAM Ceiling (`NVIDIA RTX 2050`, 4.29 GB Physical VRAM)

Measured via isolated child-process CUDA probes (`seq=512`, `micro_tokens=1024`, 5 warmup + 5 timed steps) across `33.55M → 650.12M` parameters ([results/openfrugal/evals/v4_vram_probe.json](results/openfrugal/evals/v4_vram_probe.json)):

| Model Size (`d, L, H`) | `base_2023` (FP32 AdamW) | `v3_stage2` (FP32 PolarNorMuon) | `v4_pure_gpu` (BF16-SR + 8-bit Opt + ChunkCE + Ckpt) | `v4_cpu_offload` (+ Pinned CPU 8-bit Offload) | Physical 4.29 GB Fit |
|---|---:|---:|---:|---:|---|
| **`33.55M`** (`512, 8, 8`) | `869 MB` (`81.8 ms`) | `769 MB` (`153.3 ms`) | **`632 MB`** (`247.4 ms`) | `589 MB` (`295.0 ms`) | All fit |
| **`125.83M`** (`768, 16, 12`) | `2,543 MB` (`267.7 ms`) | `2,072 MB` (`637.1 ms`) | **`1,193 MB`** (`877.3 ms`) | `1,033 MB` (`1,015.1 ms`) | All fit (`2.13×` less VRAM) |
| **`268.44M`** (`1024, 20, 16`) | `5,319 MB` *(spilled, `2,739 ms`)* | `3,817 MB` (`2,358 ms`) | **`1,864 MB`** (**`1,914.8 ms`** — faster!) | `1,561 MB` (`2,096.1 ms`) | `base_2023` spills; `v4` stays `<1.9 GB` |
| **`369.10M`** (`1024, 28, 16`) | `7,332 MB` *(spilled, `3,881 ms`)* | `5,160 MB` *(spilled, `7,000 ms`)* | **`2,175 MB`** (**`2,637.8 ms`**) | `1,763 MB` (`2,879.7 ms`) | **Only `v4` fits in 4.29 GB** |
| **`520.09M`** (`1024, 40, 16`) | `10,352 MB` *(spilled, `6,403 ms`)* | `7,175 MB` *(spilled, `24,796 ms`)* | **`2,935 MB`** (**`3,750.5 ms`**) | `2,325 MB` (`4,048.0 ms`) | **Only `v4` fits** (`3.53×` less VRAM, `6.6×` faster than `v3`) |
| **`650.12M`** (`1280, 32, 20`) | **`OOM`** | `8,659 MB` *(spilled, `40,129 ms`)* | **`3,776 MB`** (`8,070.4 ms`) | **`3,007 MB`** (**`5,586.3 ms`**) | **Only `v4` fits inside 4.29 GB** (`7.2×` faster than `v3`) |

---

## 3. Scale S (`8.91M`, `F_S = 3.50e+14`) Controlled Component Ablations

| Run | Configuration | `mean5` bpb | `web` | `edu` | `wiki` | `code` | `stories` | Train (s) | Peak VRAM | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s_v3_3d_grad` | `v3` Reference (FP32 w + FP32 opt) | `1.8607` | `1.6961` | `1.5133` | `1.8884` | `2.6464` | `1.5594` | `383.7s` | `1,342 MB` | `v3` baseline |
| `s_v4_fast_only` | Fast sampled head + batched Polar + cached RoPE + ChunkCE | **`1.8579`** | `1.6965` | `1.5145` | `1.8774` | `2.6406` | `1.5605` | `413.4s` | `1,220 MB` | Beats `v3` (`-0.0028`) |
| `s_v4_int8_opt` | + 8-bit FP32-scale (`block=128`) opt states | `1.8611` | `1.6974` | `1.5136` | `1.8805` | `2.6492` | `1.5648` | `425.1s` | `1,181 MB` | Parity (`+0.0004`) |
| **`s_v4_bf16sr_int8`** | **+ BF16 weights + IEEE-754 Stochastic Rounding** | **`1.8583`** | `1.6979` | `1.5141` | `1.8858` | **`2.6303`** | `1.5633` | `433.0s` | **`1,139 MB`** | **Beats `v3` (`-0.0024`)!** |
| `s_v4_bf16rtn_int8` | Negative control: BF16 RTN (no Stochastic Rounding) | `1.8680` | `1.6982` | `1.5167` | `1.8852` | `2.6753` | `1.5647` | `436.5s` | `1,139 MB` | `+0.0097 bpb` loss -> proves SR works |
| `s_v4_self_00625` | `v4` Champion on `self_curated_web` at `1/16×` FLOPs | `2.6579` | `2.1048` | `2.0479` | `2.4753` | `4.6275` | `2.0339` | **`27.9s`** | `1,139 MB` | Beats `s_base_2023_s0` (`2.6795`, `185.2s`) in **`6.64×` wall-clock**! |

---

## 4. Multi-Scale Results: Scale L (`33.55M`) & Scale XL (`125.83M` GPT-2 Small Class)

![v4 VRAM Ceiling and Speedup](results/openfrugal/v4_vram_and_speed.png)

### Training Compute, Real Wall-Clock Speedup, & Memory Savings
| Scale (`Params`, `F_ref`) | Run | Tokens | `mean5` bpb | vs `base_2023` BF16 FLOPs | Measured BF16 Wall-Clock Speedup | Peak Train VRAM | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **S** (`8.91M`, `3.50e+14`) | `s_base_2023_s0` | `5.32M` | `2.6795` | `1.00×` | `1.00×` | `1,224 MB` | `185.2s` |
| **S** (`8.91M`, `3.50e+14`) | `s_v4_bf16sr_int8` (`1×`) | `35.01M` | **`1.8583`** | **`14.16×`** (`>16×` self) | **`6.64×`** (`s_v4_self_00625`: `2.6579`) | **`1,139 MB`** | `433.0s` (`27.9s` at `1/16×`) |
| **L** (`33.55M`, `2.00e+15`) | `l_base_2023` | `9.36M` | `2.3971` | `1.00×` | `1.00×` | `1,588 MB` | `811.4s` |
| **L** (`33.55M`, `2.00e+15`) | `l_v3_full_100` (`v3` ref) | `47.30M` | `1.7434` | `12.91×` | `5.28×` (`l_v3_full_0125`) | `1,558 MB` | `1,203.3s` |
| **L** (`33.55M`, `2.00e+15`) | **`l_v4_full_100`** (`1×`) | `46.55M` | **`1.7372`** | **`13.37×`** | **`7.73×`** (`l_v4_full_0125`: **`2.1285`**) | **`1,244 MB`** | **`830.0s`** (**`31%` faster than `v3`**) |
| **L** (`33.55M`, `1/8×` FLOPs) | `l_v4_full_0125` | `5.83M` | **`2.1285`** | — | **`7.73×` BF16 / `15.0×` vs FP32** | `1,243 MB` | **`104.9s`** |
| **XL** (`125.83M`, `3.00e+15`) | `xl_base_2023` (`micro=1024`) | `3.78M` | `2.9017` | `1.00×` | `1.00×` | `3,062 MB` | `642.9s` |
| **XL** (`125.83M`, `1/16×`) | **`xl_v4_full_00625`** | `1.06M` | **`2.8826`** | **`>16.0×` (~`17.0×`)** | **`11.61×` BF16 / `22.5×` vs FP32** | **`1,223 MB`** | **`55.4s`** |
| **XL** (`125.83M`, `3.00e+15`) | **`xl_v4_full_100`** (`1×`) | `16.79M` | **`1.8109`** | — | — | **`1,222 MB`** (**`2.50×` less VRAM**) | `845.9s` |
| **XL** (`125.83M`, `3.00e+15`) | **`xl_v4_self_100`** (`self_curated`) | `16.79M` | **`1.8278`** (`web=1.6324`) | — | — | **`1,222 MB`** | `834.3s` |

- **Exact Growth Transitions in BF16 + 8-Bit Optimizer State:**
  - `l_v4_full_100`: `stage 1 (256, 4 -> 256, 8)`: `1.6480 -> 1.6480`, `stage 2 (256, 8 -> 512, 8)`: `1.6215 -> 1.6215` (`0.0000` transition drift).
  - `xl_v4_full_100`: `stage 1 (384, 8 -> 384, 16)`: `1.7099 -> 1.7099`, `stage 2 (384, 16 -> 768, 16)`: `1.6656 -> 1.6657` (`+0.0001 bpb` drift).

### Downstream Zero-Shot, TOST Non-Inferiority, & 0% Final Inference Parity
| Checkpoint (`Params`) | `mean5` bpb | `ARC-Easy` | `HellaSwag` | `LAMBADA` ppl (`acc`) | TOST (5 dom) | Inf Speed (`MB/s`) | Final Infer VRAM |
|---|---:|---:|---:|---|---|---:|---:|
| `l_base_2023` (`33.55M`) | `2.3971` | `25.6%` | `25.2%` | `1,171,720.6` (`0.0%`) | ref | `0.19` | `629 MB` |
| `l_v3_full_100` (`33.55M`) | `1.7434` | `35.4%` | `30.0%` | `5,632.7` (`5.0%`) | `5/5` | `0.34` | `628 MB` |
| **`l_v4_full_100`** (`33.55M`) | **`1.7372`** | `34.0%` | **`30.6%`** | `6,207.3` (**`5.6%`**) | **`5/5`** | `0.33` | **`628 MB`** (`True`) |
| `xl_base_2023` (`125.83M`) | `2.9017` | `27.0%` | `26.4%` | `5,165,398.1` (`0.0%`) | ref | `0.11` | `1,196 MB` |
| **`xl_v4_full_100`** (`125.83M`) | **`1.8108`** | `32.6%` | **`31.4%`** | `10,939.1` (**`4.6%`**) | **`5/5`** | **`0.11`** | **`1,196 MB`** (`True`) |
| **`xl_v4_self_100`** (`125.83M`) | **`1.8277`** | **`33.2%`** | `30.4%` | **`9,245.2`** (`3.0%`) | **`5/5`** | **`0.11`** | **`1,196 MB`** (`True`) |

---

## 5. Honest Caveats & What This Still Does Not Do

1. **Physical Hardware Limits Still Bound Billion-Scale From-Scratch Pretraining:** `v4` expands the 4.29 GB RTX 2050 ceiling from `~200M` (`v3` Stage 2 / `base_2023` spilling) up to **`650.12M`** parameters (`3,007 MB` with CPU offload, `3,776 MB` pure GPU). However, training a `10B` dense model *from scratch* to Chinchilla optimality (`200B` tokens = $1.2\times 10^{22}$ FLOPs) on a `1.89 TFLOP/s` 35W laptop GPU would still take decades of raw compute time even at a `20×` FLOP reduction.
2. **Scale XL Horizon & Single-Seed Runs:** `xl_base_2023` and `xl_v4_*` were run for `F_XL = 3.00e+15` FLOPs (`16.79M` tokens for `v4`, under-trained relative to Chinchilla `20D ≈ 2.5B` tokens) and single seed `0`, because of single-GPU wall-clock constraints.
3. **Why `grad_ckpt` Uses a `50M` Threshold:** Always-on activation checkpointing slows small models (`430s → 652s` at `8.91M`); enabling it only above `50M` parameters (`grad_ckpt_min_params=50_000_000`) gave both the `31%` Scale L wall-clock speedup and the `1,222 MB` Scale XL memory footprint.
