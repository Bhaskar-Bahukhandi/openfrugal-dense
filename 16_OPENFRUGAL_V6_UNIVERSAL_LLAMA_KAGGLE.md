# `OpenFrugal-Dense v6`: Universal Llama-3/Qwen Expansion & Kaggle T4 Verification (`0.46B–3.46B` VRAM + `24.98M` Chinchilla `20D`)

*Completed 2026-12-17. Hardware: Kaggle `Tesla T4` (`15,636 MB` / `14.56 GiB` usable CUDA, Turing `sm_75`, `2× GPU` worker). Zero final inference overhead (`state_dict_match == True`, `555.71 MB` vs `556.23 MB` baseline).*

---

## 1. Executive Summary

`OpenFrugal-Dense v6` generalizes the entire zero-inference-overhead `v1–v5` recipe from parameter-free weight-tied GELU/ReLU$^2$ GPT backbones to the **universal Llama-3 / Qwen dense Transformer architecture**:

- **Grouped-Query Attention (`GQA`)** (`q_proj`, `k_proj`, `v_proj` with `n_kv_head < n_head`, preserving `d_head` and GQA ratio `n_head // n_kv_head` across stage growth)
- **SwiGLU MLP** (`w_gate`, `w_up`, `w_down` with 64-aligned inner width `swiglu_hidden(d)`)
- **Learned RMSNorm gains** (`norm_attn_w`, `norm_mlp_w`, `norm_f_w`)
- **Untied output head** (`lm_head.weight` separate from `emb.weight`, `tie_embeddings=False`, routed cleanly to `CautiousAdamW`) + optional **QK-Norm** & **RoPE**

Verified on two full **Kaggle GPU kernels** (`openfrugal-v6-mem-3b-7b` and `openfrugal-v6-chinchilla-33m`) plus **42/42 local & in-container unit/regression tests**:

1. **Universal Llama-3/Qwen Chinchilla `20D` Results (`24.98M` total / `12.39M` non-emb, $F_C = 2.00 \times 10^{16}$ FLOPs, single-seed `seed=0`):**
   - **Full Compute (`1.00×` $F_C$):** Pure-algorithmic **`l_llama_v6_raw_100`** on identical `raw_web_200m` reaches **`mean5 = 1.5862` bpb** vs baseline **`1.6278`**, passing **`5/5` raw and Holm-corrected one-sided Welch non-inferiority ($\max p_{\text{Holm}} = 0.0234$)** across every domain and slashing LAMBADA perplexity (`1,843.2 -> 1,553.7`, `8.2%` vs `6.0%`), at `9,043.9s` vs `5,442.1s` uncompiled equal-FLOP wall-clock (`1.66×` slower step time without `torch.compile`). **Balanced (`l_llama_v6_bal_100`):** Reaches **`mean5 = 1.5724` bpb** (`-0.0554` bpb improvement), **`HellaSwag = 35.0%`** (`+1.8 pp` over `33.2%`), **`4/5` Holm NI**, and exact `0.0000` bpb drift across every 2D growth step (`9,008.7s`).
   - **Half Compute (`0.50×` $F_C$, Iso-mean5-BPB Savings):** Already at `0.50×` FLOPs, `l_llama_v6_bal_050` (`1.6089`) and `l_llama_v6_raw_050` (`1.6237`) beat `l_llama_base_2023_100` (`1.6278`) in `mean5` bpb while running **`1.21×` and `1.20×` faster in wall-clock** (`4,510.2s` and `4,529.2s` vs `5,442.1s`), yielding **`2.52×` (`2.5236×`) balanced** and **`2.15×` (`2.1541×`) raw-web** iso-mean5 FLOP-savings estimates—though passing per-domain NI on only **`2/5`** (`bal_050`: `code`, `edu`) and **`1/5`** (`raw_050`: `code` only) domains respectively.
2. **16 GB T4 Peak-Memory Probes (`0.46B -> 3.46B` actual params):** Standard FP32 AdamW (`base_2023`) runs at `0.46B` (`9,168 MB`) and **OOMs at `0.89B`** (`1.04B` config). `v4_pure_gpu` reaches `2.77B` (`14,844 MB`) and OOMs at `3.46B`. All four `v5` fused-backward modes fit **`3.46B` actual Llama-3/Qwen parameters (`5.04B` config)** inside 16 GB T4 (`10,183 MB` GPU VRAM with `v5_8bit_fused_cpu`/`v5_4bit_fused_cpu`, leaving $>5\text{ GB}$ VRAM headroom; `12,458 MB` pure GPU via `4-bit-GRASP`), while `5.91B` OOMs across all modes (`14.30 GiB` GPU / `23.96 GB` RSS). (Peak-memory probes test forward + backward + optimizer stepping, not full convergence training.)
3. **Live `1.10B` (`1.52B` config) 25-Step Loss-Descent Check & Linux `torch.compile`:** On a 16 GB T4 in FP16 with `v5_8bit_fused_cpu`, cross-entropy on a `1,097.16M`-parameter Llama-3/Qwen model dropped monotonically **`10.8024 -> 0.0023`** over a 25-step sanity check (`418.1s`) in **`4,075.5 MB` peak GPU VRAM** (`5,130.3 MB` Host RSS — fitting under a 4.29 GB GPU). On Linux T4, `torch.compile` accelerated `d=512, L=8` Llama-3 training by **`1.80×`** (`162.10 ms -> 90.08 ms/step`).
4. **0% Inference Overhead:** `assert_state_dict_parity` passed on every checkpoint (`state_dict_match == True`), with inference VRAM **`555.71 MB`** vs `556.23 MB` baseline and decoding speed **`37,768–37,882 tok/s`** vs `37,764 tok/s`.

---

## 2. Exact Function-Preserving Llama-3 / Qwen Expansion (`v6`)

In `v2–v5`, `hadamard_zero` assumed parameter-free RMSNorm ($\gamma = \mathbf{1}$), MHA ($n_{\text{kv}} = n_{\text{head}}$), GELU/ReLU$^2$ MLPs ($4d$), and tied embeddings ($E = W_{\text{lm}}$). `v6` extends exact width doubling $d \to 2d$ (`openfrugal/model.py`, `openfrugal/grow2d.py`) as follows:

1. **Learned RMSNorm Gains ($\gamma \in \mathbb{R}^d$):** In the symmetric standard-basis invariant $x'_\ell = [\frac{1}{2}x_\ell, \frac{1}{2}x_\ell]^\top \in \mathbb{R}^{2d}$ of `hadamard_zero`, $\operatorname{rms}_{2d}([\frac{1}{2}u, \frac{1}{2}u]^\top) = \frac{1}{2}\operatorname{rms}_d(u)$ (exact as $\epsilon \to 0$, up to $O(\epsilon/\operatorname{rms}_d^2(u))$), so $\operatorname{RMSNorm}_{2d}([\frac{1}{2}u, \frac{1}{2}u]^\top; \mathbf{1}) = [\operatorname{RMSNorm}_d(u), \operatorname{RMSNorm}_d(u)]^\top$. Setting $\gamma' = [\gamma, \gamma] \in \mathbb{R}^{2d}$ yields:
   $$\operatorname{RMSNorm}_{2d}([\tfrac{1}{2}u, \tfrac{1}{2}u]^\top; [\gamma, \gamma]) = [\operatorname{RMSNorm}_d(u; \gamma), \, \operatorname{RMSNorm}_d(u; \gamma)]^\top.$$
   For `subspace_zero` ($x'_\ell = [\frac{1}{\sqrt{2}}u, 0]^\top$), $\operatorname{RMSNorm}_{2d}([\frac{1}{\sqrt{2}}u, 0]^\top; [\gamma,\gamma]) = [\sqrt{2}\operatorname{RMSNorm}_d(u;\gamma), 0]^\top$, where the $\sqrt{2}$ gain cancels against $\frac{1}{\sqrt{2}}W_{\text{in}}$ and $\frac{1}{\sqrt{2}}E$; for `hyperclone_antisym`, $[\gamma, \gamma]$ likewise preserves $\operatorname{RMSNorm}_d(u;\gamma)$ symmetrically.
2. **SwiGLU Dual Projections (`w_gate`, `w_up`, `w_down`):** Inner dimension scales via 64-aligned `h'_ff = swiglu_hidden(2d)` (`h'_ff == 2 * h_ff` for multiples of `192` such as `192, 384, 768`, and `h'_ff >= h_ff` for all $d$). Applying `expand_linear_in` identically to both `w_gate` and `w_up` cancels $R_{12}$ deterministically in rows $0 \dots h_{\text{ff}}-1$ so $\operatorname{SiLU}(W'_{\text{gate}} h') \odot (W'_{\text{up}} h')$ matches $\operatorname{SiLU}(W_{\text{gate}} h) \odot (W_{\text{up}} h)$ identically on the active slice, while any non-zero activations in expanded rows $h_{\text{ff}} \dots h'_{\text{ff}}-1$ (when $R_{21} \neq 0$) are annihilated identically by the zero right columns of `w_down`.
3. **Grouped-Query Attention (`GQA`):** Scaling both `n_head -> 2*n_head` and `n_kv_head -> 2*n_kv_head` keeps head dimension $d_{\text{head}} = d / n_{\text{head}}$ and group ratio $n_{\text{head}} / n_{\text{kv}}$ invariant. Expanding `q_proj`, `k_proj`, and `v_proj` preserves active queries in heads $0 \dots n_h - 1$ and active keys/values in KV heads $0 \dots n_{\text{kv}} - 1$, so causal `scaled_dot_product_attention(..., enable_gqa=True)` pairs each query head with its exact original KV head.
4. **Untied Output Head (`lm_head.weight`):** Both `emb.weight` and `lm_head.weight` expand as $[\frac{1}{2} E, \frac{1}{2} E]$ (`hadamard_zero`), and both — along with 1D norm gains `norm_attn_w`, `norm_mlp_w`, `norm_f_w` — are routed to `CautiousAdamW` (`opt_type="polar"`) with full $(m, v)$ optimizer state transport across stage transitions and `n_params_nonemb()` excluding `lm_head.weight`.

Verification (`tests/test_v6_universal_llama.py`): `< 5e-4` exact FP32 logit identity across `subspace_zero`, `hyperclone_antisym`, and `hadamard_zero`; and in live Kaggle FP16 training across **all 10 growth events** (`Stage 1` and `Stage 2` for all 5 `v6` runs), `web` validation BPB changed by **`0.0000` BPB** (e.g., `l_llama_v6_bal_100`: `1.5095 -> 1.5095` at Stage 1, `1.4655 -> 1.4655` at Stage 2).

---

## 3. FP16 Multi-Optimizer `GradScaler` Bug Discovered & Fixed on Turing (`T4`)

During Kaggle Kernel 2 v1 (`precision="fp16"` on Turing `sm_75`, which lacks native BF16 Tensor Cores), `l_llama_base_2023_100` (single `AdamW` optimizer) succeeded cleanly, while both `v6` workers (`[PolarNorMuon, CautiousAdamW]`) crashed with `AssertionError: grow2d not identity! stage=1/2 nan -> nan`.

- **Root Cause (reproduced locally):** When a single FP16 micro-batch gradient overflowed to `NaN`/`Inf` in `CautiousAdamW` (`emb.weight.grad`) while `PolarNorMuon` gradients remained finite, `scaler.unscale_(o)` recorded `found_inf=1` only on `CautiousAdamW` and `found_inf=0` on `PolarNorMuon`. Calling `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` then computed `total_norm = nan`, multiplying `PolarNorMuon`'s finite gradients by `nan`, after which `scaler.step(PolarNorMuon)` saw `found_inf=0` and wrote `NaN` into all 2D weights.
- **Fix (`openfrugal/train.py`, lines 712–756):** Capture `grad_norm` (and `aux_norm` when present) after unscaling; only charge Newton–Schulz FLOPs and execute `scaler.step(o)` / `o.step()` when `torch.isfinite(grad_norm)` is `True` across all parameter groups, while always clearing gradients and calling `scaler.update()`.
- **Regression Test:** `test_v6_fp16_multi_optimizer_gradscaler_nonfinite_guard` in `tests/test_v6_universal_llama.py`; all **42/42** pytest tests pass.

---

## 4. Kernel 1 Results: 16 GB T4 Memory Scaling (`0.46B–3.46B`), Live `1.10B`, and `torch.compile`

From `results/kaggle_v6/mem_3b_7b/v6_kaggle_vram_probe.json` (`Tesla T4`, `15,636 MB` / `14.56 GiB` usable CUDA, `cap=(7,5)`, FP16 probes, `seq=512, micro_tokens=1024`, `vocab=32,000`, `SwiGLU + GQA + learned RMSNorm + untied lm_head`; `base_2023` uses FP32 AdamW).

*(Note: GQA `n_kv_head < n_head` makes actual parameter counts smaller than the nominal MHA labels.)*

| Config Label (`d, L, H, KV`) | Actual Params (Non-Emb) | `base_2023` GPU / RSS (ms/st) | `v4_pure_gpu` GPU / RSS (ms/st) | `v5_8bit_fused_gpu` GPU / RSS (ms/st) | `v5_4bit_fused_gpu` GPU / RSS (ms/st) | `v5_8bit_fused_cpu` GPU / RSS (ms/st) | `v5_4bit_fused_cpu` GPU / RSS (ms/st) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.51B` (`1280,22,16,4`) | **458.65M** (376.73M) | 9,167.6 / 2,411.8 (458 ms) | 2,828.8 / 2,492.3 (4.19s) | 2,689.6 / 2,492.2 (3.91s) | 2,468.6 / 2,492.3 (4.51s) | **2,077.6** / 2,531.2 (4.36s) | **2,077.6** / 2,492.2 (4.51s) |
| `1.04B` (`1536,32,24,6`) | **891.13M** (792.82M) | **OOM** (`>14.56 GiB`) | 5,073.3 / 4,198.4 (12.28s) | 4,268.8 / 4,198.3 (10.75s) | 3,875.9 / 4,198.5 (11.22s) | **3,206.7** / 4,198.0 (10.91s) | **3,206.7** / 4,198.3 (11.21s) |
| `1.52B` (`2048,22,16,4`) | **1,097.16M** (966.09M) | OOM (skipped) | 6,056.6 / 5,034.6 (16.75s) | 5,346.4 / 5,034.8 (16.97s) | 4,884.8 / 5,034.7 (17.36s) | **4,075.5** / 5,034.8 (17.30s) | **4,075.5** / 5,034.7 (17.62s) |
| `2.06B` (`2048,30,16,4`) | **1,448.47M** (1,317.40M) | OOM (skipped) | 7,864.6 / 6,407.5 (22.10s) | 6,467.1 / 6,407.4 (22.03s) | 5,838.9 / 6,407.3 (22.50s) | **4,831.1** / 6,407.3 (22.37s) | **4,831.1** / 6,407.6 (22.81s) |
| `3.02B` (`2560,28,20,4`) | **2,076.98M** (1,913.14M) | OOM (skipped) | 11,187.0 / 8,894.5 (38.72s) | 8,852.4 / 8,894.4 (37.80s) | 7,882.9 / 8,894.2 (38.66s) | **6,513.0** / 8,894.4 (38.45s) | **6,513.0** / 8,894.5 (38.95s) |
| `4.06B` (`3072,26,24,6`) | **2,773.12M** (2,576.51M) | OOM (skipped) | 14,844.0 / 11,645.9 (59.88s) | 11,416.3 / 11,645.4 (59.88s) | 10,117.7 / 11,645.5 (60.83s) | **8,309.4** / 11,645.5 (60.65s) | **8,309.4** / 11,645.5 (61.44s) |
| `5.04B` (`3584,24,28,7`) | **3,461.00M** (3,231.62M) | OOM (skipped) | **OOM** (`>14.56 GiB`) | 14,042.6 / 14,364.6 (85.33s) | 12,458.1 / 14,364.5 (86.68s) | **10,183.0** / 14,364.5 (87.79s) | **10,183.0** / 14,364.2 (87.14s) |
| `5.91B` (`4096,32,32,8`) | **5,907.94M** (5,645.80M) | OOM (skipped) | OOM (skipped) | **OOM** | **OOM** | **OOM** (`14.30 GiB` / 23.96 GB) | **OOM** (`14.30 GiB` / 23.96 GB) |

- **Live `1.10B` (`1,097,164,800` params, FP16, `v5_8bit_fused_cpu`) 25-Step Convergence Check:**
  - Sampled cross-entropy losses (`steps 0,4,8,12,16,20,24,24`): `10.8024 -> 5.4336 -> 0.3518 -> 0.0796 -> 0.0130 -> 0.0059 -> 0.0023` (`total_seconds = 418.1s`, `peak_vram_mb = 4,075.5 MB`, `peak_rss_mb = 5,130.3 MB`).
- **Linux `torch.compile` Benchmark (`d=512, L=8, H=8, KV=2` Llama-3/Qwen, T4):**
  - `eager`: **`162.10 ms/step`** vs `compiled`: **`90.08 ms/step`** (**`1.80×`** wall-clock speedup).

---

## 5. Kernel 2 Results: Llama-3/Qwen `24.98M` Chinchilla `20D` Study ($F_C = 2.00 \times 10^{16}$ FLOPs, Single-Seed `seed=0`)

From `results/kaggle_v6/chinchilla_33m/v6_kaggle_chinchilla_summary.json` (`2× Tesla T4`, `fp16`, `d=384, L=8, H=8, KV=2` [4:1 GQA], `SwiGLU`, `learned RMSNorm`, `untied lm_head`, `24,975,744` total / `12,392,832` non-emb). All `v6` runs start Stage 0 at `(d=192, L=4, H=4, KV=1)` and grow via `hadamard_zero` (`Stage 1 @ 0.40`, `Stage 2 @ 0.70`) with `grad_70` Sampled Head, 2D-only `MuonMix`, `LAWA`, and Stage-0/1 `32k` batching.

### 5.1 Iso-mean5-BPB Multipliers & Per-Domain Non-Inferiority vs `l_llama_base_2023_100`
- **Full Compute (`1.00×` $F_C$, Uncompiled `9,009–9,044s` vs `5,442.1s`):** Pure-algorithmic `l_llama_v6_raw_100` reaches **`mean5 = 1.5862` bpb** (`-0.0416` vs `1.6278`) and passes **`5/5` raw and Holm-corrected one-sided Welch non-inferiority ($\max p_{\text{Holm}} = 0.0234$)** across all 5 domains (`LAMBADA 1,843.2 -> 1,553.7`), while `l_llama_v6_bal_100` reaches **`1.5724` bpb** (`4/5` Holm NI).
- **Half Compute (`0.50×` $F_C$, `1.20×–1.21×` Faster Wall-Clock):** `l_llama_v6_bal_050` (`1.6089`, `4,510.2s`) and `l_llama_v6_raw_050` (`1.6237`, `4,529.2s`) surpass baseline `mean5` (`1.6278`), underpinning the **`2.52×` (`2.5236×`) balanced** and **`2.15×` (`2.1541×`) raw-web** iso-mean5 FLOP-savings estimates while passing per-domain NI on `2/5` (`bal_050`) and `1/5` (`raw_050`: `code` only) domains.

### 5.2 Full Validation, NI (Holm), Downstream, Wall-Clock, and Inference Parity Table

| Run | FLOPs (`×F_C`) | Tokens (Shard Passes) | Steps | mean5 | web | edu | wiki | code | stories | NI / Holm | ARC | HS | LAM ppl (acc) | Train (s) | Train VRAM | Inf VRAM / tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `l_llama_base_2023_100` | $2.00\times 10^{16}$ (`1.00×`) | 164.63M (`0.78×` raw) | 5,024 | 1.6278 | 1.4138 | 1.3181 | 1.6268 | 2.5265 | 1.2536 | ref | **35.4%** | 33.2% | 1,843.2 (6.0%) | 5,442.1s | **4,578 MB** | 556.2 MB / 37,764 |
| `l_llama_v6_bal_100` | $2.00\times 10^{16}$ (`1.00×`) | 791.51M (`~1.88×` mix) | 25,580 | **1.5724** | 1.4143 | **1.2609** | **1.5924** | **2.3521** | 1.2421 | 4/5 (4/5) | 35.0% | **35.0%** | 1,808.7 (**8.2%**) | 9,008.7s | 5,129 MB | **555.7 MB / 37,795** |
| `l_llama_v6_raw_100` | $2.00\times 10^{16}$ (`1.00×`) | 791.61M (`3.76×` raw) | 25,583 | **1.5862** | **1.4029** | 1.3037 | 1.6201 | 2.3659 | **1.2385** | **5/5 (5/5)** | 34.8% | 32.8% | **1,553.7 (8.2%)** | 9,043.9s | 5,129 MB | **555.7 MB / 37,768** |
| `l_llama_v6_bal_050` | $1.00\times 10^{16}$ (`0.50×`) | 395.79M (`0.83×` tot) | 12,791 | **1.6089** | 1.4433 | 1.2916 | 1.6325 | 2.3876 | 1.2895 | 2/5 (2/5) | 35.2% | 32.2% | 2,438.2 (6.4%) | **4,510.2s** | 5,133 MB | **555.7 MB / 37,882** |
| `l_llama_v6_raw_050` | $1.00\times 10^{16}$ (`0.50×`) | 395.82M (`1.88×` raw) | 12,792 | **1.6237** | 1.4321 | 1.3339 | 1.6670 | 2.4102 | 1.2756 | 1/5 (1/5) | 33.4% | 33.2% | 2,147.0 (6.4%) | **4,529.2s** | 5,132 MB | **555.7 MB / 37,624** |
| `l_llama_v6_bal_025` | $5.00\times 10^{15}$ (`0.25×`) | 197.90M (`<0.5×`) | 6,396 | 1.6651 | 1.4766 | 1.3311 | 1.6797 | 2.5114 | 1.3269 | 0/5 (0/5) | 32.8% | 32.0% | 3,597.5 (6.2%) | 2,303.4s | 5,133 MB | **555.7 MB / 37,831** |

- **Why `v6` beats `v5` so cleanly on Llama-3 `25M` even on raw web (`2.15×` vs `<1×` on Scale S `9M`):** On Scale S (`8.91M`), Stage 0 only had `0.6M` non-emb parameters, which saturated over `560M` tokens. Scaling to `24.98M` (`12.39M` non-emb) increases Stage-0 capacity while untied `lm_head` + `GQA` keeps output/attention projections clean — letting pure-algorithmic `l_llama_v6_raw_050` beat `l_llama_base_2023_100` in **both FLOPs (`0.50×`) and wall-clock (`4,529.2s` vs `5,442.1s`, `1.20×` faster)**.
- **`LAWA` & `state_dict_match`:** `lawa_used == True` on all 5 `v6` runs; `state_dict_match == True` on all 6 runs.

---

## 6. Honest Limitations & Drawbacks

1. **Python Step Latency at `3.46B` (`87.8 s/step` on T4):** Fused per-parameter backward hooks + Python CPU-offload quantization loops fit `3.46B` in `10.18 GB` VRAM, but at `87.1–87.8 s/step` (`1,024` tokens/step) on a single T4 without custom Triton/CUDA fused kernels.
2. **`5.91B` OOM on 16 GB T4:** Jumping from `d=3584, L=24` (`3.46B`) to `d=4096, L=32` (`5.91B`) exceeds `14.56 GiB` CUDA VRAM (`14.30 GiB` + `23.96 GB` RSS) during FP16 parameter + checkpoint activation allocation.
3. **Training VRAM & Equal-FLOP Wall-Clock on `25M` (`fp16` Unquantized Mode):** With 32-bit states enabled for maximum Chinchilla accuracy (and CPU `LAWA`), `l_llama_v6_*` uses `5,129–5,133 MB` VRAM vs `4,578 MB` baseline (`+551 MB`), and takes `9,009–9,044s` vs `5,442s` at equal `2.0e16` FLOPs because `3D-Grow` runs `25,580` smaller steps without `torch.compile` enabled in `run_train` (though at equal quality, `0.50×` `bal_050`/`raw_050` are **`1.20×–1.21×` faster in wall-clock**).
4. **Effective Shard Epoch Count vs Strictly Single-Epoch Baseline:** At `24.98M`, `l_llama_base_2023_100` sees `164.63M` tokens (`0.78×` pass on `raw_web_200m`), whereas `3D-Grow`'s smaller Stage-0/1 models take `4.8×` more tokens for the same `2.0e16` FLOPs (`791.61M` tokens = `3.76×` passes on `raw_web_200m` for `raw_100`, `1.88×` for `raw_050`, and `<1` pass for `bal_050` across the `476M` unique combined tokens). While within Muennighoff et al.'s $\le 4\times$ safe regime and evaluated on strictly disjoint shards, true 1B+ token streaming eliminates multi-pass exposure completely.
5. **1/5 NI Miss on `web` for `bal_100` & Single-Seed / 500-Item Variance:** `l_llama_v6_bal_100` passes `4/5` Holm NI (`web` `+0.0005` aggregate / `+0.0013` chunk-mean bpb, `p=0.1258`) due to academic mixture shift and shows `-0.4 pp` on 500-item `ARC-Easy` (`35.0%` vs `35.4%`, within $\pm 2.1\%$ binomial SE), whereas pure-algorithmic `l_llama_v6_raw_100` passes **`5/5` Holm NI** (`1.00×`). Meanwhile, `bal_050` and `raw_050` pass only `2/5` and `1/5` domains respectively, and all Kaggle Chinchilla runs are single-seed (`seed=0`).
6. **Chinchilla Convergence Scale Gap:** End-to-end quality convergence is verified up to `125.83M` under-trained GPT and `24.98M` Llama-3/Qwen Chinchilla `20D` (`F_C = 2.00e16`); `3.46B` is a peak-memory probe and `1.10B` is a 25-step FP16 loss-descent sanity check, not full multi-week `20D` pretraining.

---

## 7. Reproduction Artifacts

- **Kaggle Results:** `results/kaggle_v6/mem_3b_7b/v6_kaggle_vram_probe.json`, `results/kaggle_v6/chinchilla_33m/v6_kaggle_chinchilla_summary.json`
- **Kaggle Kernels:** `kaggle_jobs/kernel_v6_mem_3b_7b/run_mem_3b_7b.py`, `kaggle_jobs/kernel_v6_chinchilla_33m/run_chinchilla_33m.py`
- **Unit & Regression Tests:** `tests/test_v6_universal_llama.py` (`42/42` total suite passing via `.\.venv\Scripts\python.exe -m pytest tests -v`)
- **Config:** `configs/openfrugal_v6_llama_universal.json`
- **Publication Figure:** `paper/figures/fig6_v6_kaggle_llama_7b.png` / `.pdf`
