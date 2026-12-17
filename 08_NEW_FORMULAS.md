# 08 — Improving the Mathematical Training Formulas (Zero Extra Final Memory)

## Hard theorems vs. improvable training equations

You cannot rewrite hard mathematical limits—Shannon's entropy floor ($L(p_\theta) \ge H(X)$), the Data Processing Inequality ($I(Y;Z) \le I(Y;X)$), the Cramér–Rao sample floor ($\gtrsim N/2D$), the GPU Roofline bound, or the fact that averaging nonlinear MLP experts does not equal a mixture of outputs ($\sum_e w_e W_{2,e}\sigma(W_{1,e}x) \neq \bar{W}_2\sigma(\bar{W}_1 x)$).

What we *can* rewrite are the **training equations** that attack the *soft* walls and hidden assumptions behind those limits:
- **Conditioning ($\kappa$) & update geometry** (improving on standard `Muon` without adding final inference memory),
- **Empirical scaling-law constants ($A, B$)** in $L(N,D) = E + A/N^\alpha + B/D^\beta$ (where reducible loss scales as $C^{-\gamma}$ with $\gamma = \alpha\beta/(\alpha+\beta) \approx 0.15$),
- **The constant `6` in `C ≈ 6ND`** (reducing backward-pass or sequence-length cost),
- **Sparse 1-hot next-token supervision** (extracting richer per-step signal before stripping temporary heads), and
- **Nonlinear collapse barriers** (bridging function-space gaps via distillation or smoother splitting).

Every formula below was implemented in [lab.py](lab/lab.py) with **exact FLOP accounting** (including extra heads, teacher passes, entropy math, and Newton–Schulz iterations) and verified against `state_dict_match == True` (**0 extra final parameters or inference VRAM**).

---

## The 8 New / Improved Formulas Tested

| # | Formula (`lab.py` token) | Exact Mathematical Equation | Wall Attacked |
|---|---|---|---|
| 1 | **`normuon,cwd,split_qkv`** | Split $Q,K,V$ before polar orthogonalization ($O_c = \text{NS}_5(M_c)$); row-RMS equalization with Frobenius preservation $\tilde{O} = \frac{O / \sqrt{\hat{v}_{\text{row}} + \epsilon}}{\|O / \sqrt{\hat{v}_{\text{row}} + \epsilon}\|_F}\|O\|_F$ ($\hat{v}_{\text{row}} = \text{EMA}_{\beta_2}(\text{mean}_{\text{cols}}(O^2))/(1-\beta_2^t)$); **Cautious Weight Decay** $W \leftarrow W - \eta \lambda W \odot \mathbf{1}[\tilde{O} \odot W > 0] - \eta s \tilde{O}$. | Conditioning $\kappa$ & destructive decay |
| 2 | **`ns3`** | Replace 5 Newton–Schulz steps with 3 steps ($X_{k+1} = a X_k + (b X_k X_k^\top + c (X_k X_k^\top)^2) X_k$, $a=3.4445, b=-4.7750, c=2.0315$). Verified `max_sv = 1.2023 < 1.5`. | Optimizer FLOP overhead |
| 3 | **`grow_smooth`** | At $0.35\,C$, interleave each block $b \mapsto (b_a, b_b)$ with residual exit weights scaled by $\tfrac{1}{2}$ ($W_o \leftarrow \tfrac{1}{2}W_o, W_{\text{proj}} \leftarrow \tfrac{1}{2}W_{\text{proj}}$) so $b_a(b_b(x)) = x + g(x) + O(\|g\|^2)$, opposite $\pm 10^{-3}$ entry noise, and inherited momentum ($\text{buf} \leftarrow 0.5\,\text{buf}$ on halved exits). | Constant `6` / depth cost + growth shock |
| 4 | **`multirate`** | For $0.25 \le \text{frac} < 0.70$, run lower half of blocks under `no_grad()` on 2 of every 3 steps ($g_{\text{low}} = 0$), charging $1\times$ forward FLOPs for lower blocks and $3\times$ fwd+bwd for upper blocks. | Constant `6` in `6ND` |
| 5 | **`mtp_drop`** | Add temporary identity-init heads predicting $t+2$ and $t+3$ from final hidden state $h_t$: $\mathcal{L} = \mathcal{L}_{+1} + 0.25\,d(t)\,\mathcal{L}_{+2} + 0.15\,d(t)\,\mathcal{L}_{+3}$, then delete heads before cooldown while keeping backbone momentum. | Sparse 1-hot supervision |
| 6 | **`ent_reweight`** | Reweight tokens by detached predictive entropy $H_t = -\sum_v p_t(v)\log p_t(v)$: $w_t = \text{clip}(H_t^{\gamma(t)}, 0.3, 2.5)/\bar{w}$, $\mathcal{L} = \frac{1}{N}\sum_t w_t \ell_t$ with $\gamma(t)$ decaying $0.5 \to 0$. | Uniform token waste (1-hot / easy tokens) |
| 7 | **`hybrid_patch`** | Before $0.55\,C$, interleave 75% ordered $K=2$ patch steps with 25% $K=1$ anchor steps, then drop temporary patch projections while preserving backbone optimizer state. | Quadratic attention & sequence length $T$ |
| 8 | **`moe_kd`** | Train 4-expert top-1 MoE with ramped attraction ($0.50 \to 0.70\,C$); at $0.70\,C$ snapshot frozen MoE teacher, collapse experts to usage-weighted mean, then train with $\mathcal{L} = 0.7\,\tau^2 D_{\text{KL}}(p_T^\tau \| p_S^\tau) + 0.3\,\mathcal{L}_{\text{CE}}$ ($\tau=1.5$) until $0.85\,C$. | Nonlinear weight-merging barrier |

---

## Experimental Scoreboard (RTX 2050, TinyStoriesV2)

All **46 runs** in `lab/results/` passed `lab/analyze.py` with `failures=0`, finite losses, and exact `state_dict_match == True` (`4,718,592` non-embedding params at `d=256`; `14,155,776` at `d=384`).

### Round 1 — 8 New Formulas vs. v1 Champion `muon,slw` (`4.72M` params, `F2 = 1.50e+14`)

Baseline to beat: `s3_stack_100` (`muon,slw`: `1.1760 bpb`, `p90 = 1.4968`). Positive `Delta vs v1` = lower (better) `bpb`.

| Run | Method | Final bpb | Delta vs v1 | Final p90 | Delta p90 | Train (s) | VRAM (MB) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`f1_normuon_cwd`** | `muon,slw,normuon,cwd,split_qkv` | **1.1587** | **+0.0173** | **1.4662** | **-0.0307** | 84.5 | 1968 | Clear winner |
| `f1_grow_smooth` | `muon,slw,grow_smooth` | **1.1725** | +0.0035 | **1.4830** | -0.0139 | 78.1 | 1969 | `grow 1.427->2.262`, 380 steps |
| `f1_ent_reweight` | `muon,slw,ent_reweight` | 1.1783 | -0.0023 | 1.4808 | -0.0161 | 77.4 | 1985 | Better tail `p90`, flat mean |
| `f1_mtp_drop` | `muon,slw,mtp_drop` | 1.1815 | -0.0055 | 1.4903 | -0.0065 | 76.6 | 2004 | `mtp_drop@1.341`, 272 steps |
| `f1_ns3` | `muon,slw,ns3` | 1.2360 | -0.0601 | 1.5478 | +0.0510 | 75.8 | 1968 | 3 NS steps under-orthogonalized |
| `f1_hybrid_patch` | `muon,slw,hybrid_patch` | 1.2464 | -0.0704 | 1.5663 | +0.0695 | 76.5 | 1970 | `patch_sw@1.934` (vs `5.665` in `patch2`) |
| `f1_moe_kd` | `muon,slw,moe_kd` | 1.2660 | -0.0901 | 1.5940 | +0.0972 | 101.9 | 2294 | `collapse 1.366->1.945->kd_end@1.359`, `kd_flops=3.6%` |
| `f1_multirate` | `muon,slw,multirate` | 1.3289 | -0.1530 | 1.6486 | +0.1518 | 76.9 | 1968 | 318 vs 282 steps |

### Round 2 — New Champion Verification (`muon,slw,normuon,cwd,split_qkv`, `4.72M` params)

Only `f1_normuon_cwd` cleared the Round-2 gate (`delta >= +0.005 bpb` and `p90 <= 1.4968`).

| Run | Method | FLOPs | Seed | Final bpb | Final p90 | Train (s) |
|---|---|---:|---:|---:|---:|---:|
| `f2_champ_100` | `muon,slw,normuon,cwd,split_qkv` | 1.50e+14 | 0 | **1.1586** | **1.4615** | 82.4 |
| `f2_champ_seed1` | `muon,slw,normuon,cwd,split_qkv` | 1.50e+14 | 1 | **1.1633** | **1.4642** | 82.5 |
| `f2_champ_075` | `muon,slw,normuon,cwd,split_qkv` | 1.12e+14 | 0 | 1.2358 | 1.5582 | 61.8 |
| `f2_champ_050` | `muon,slw,normuon,cwd,split_qkv` | 7.50e+13 | 0 | **1.3693** | **1.6963** | 42.3 |
| `f2_champ_025` | `muon,slw,normuon,cwd,split_qkv` | 3.75e+13 | 0 | 1.8699 | 2.2471 | 21.9 |

- **2-seed spread:** `1.1586` vs `1.1633 bpb` (`0.0047 bpb` — very consistent).
- **Post-cooldown iso-quality FLOP multiplier vs tuned AdamW (`s2_baseline` = `1.4777`):** **`2.32×`** (up from v1 `muon,slw`'s **`2.20×`**).
- **Post-cooldown iso-quality FLOP multiplier vs v1 `muon,slw` (`1.1760`):** **`1.07×`**.

### Round 3 — 3× Scale Transfer (`14.16M` non-emb params, `F4 = 3.00e+14`)

| Run | Method | FLOPs | Final bpb | Delta vs `s4_v1` | Final p90 | Train (s) |
|---|---|---:|---:|---:|---:|---:|
| `s4_base_100` | `baseline` (AdamW) | 3.00e+14 | 1.7494 | -0.5052 | 2.1212 | 122.8 |
| `s4_stack_100` | `muon,slw` (v1) | 3.00e+14 | 1.2442 | +0.0000 | 1.5553 | 243.0 |
| **`f3_scale_100`** | `muon,slw,normuon,cwd,split_qkv` | 3.00e+14 | **1.2322** | **+0.0121** | **1.5499** | 416.3* |
| `f3_scale_075` | `muon,slw,normuon,cwd,split_qkv` | 2.25e+14 | 1.3442 | -0.1000 | 1.6687 | 121.7 |
| `f3_scale_050` | `muon,slw,normuon,cwd,split_qkv` | 1.50e+14 | 1.6056 | -0.3614 | 1.9760 | 80.5 |
| `f3_scale_025` | `muon,slw,normuon,cwd,split_qkv` | 7.50e+13 | 2.3780 | -1.1338 | 2.7354 | 40.4 |

\*`f3_scale_100` hit laptop GPU thermal/power throttling (`416.3s` vs `121.7s` at `0.75×` budget and `80.5s` at `0.50×` budget).

- **14.16M post-cooldown iso-quality FLOP multiplier vs tuned AdamW (`s4_base_100`):** **`2.28×`** (up from v1 `muon,slw`'s **`2.14×`**).
- **14.16M post-cooldown iso-quality FLOP multiplier vs v1 `muon,slw` (`s4_stack_100`):** **`1.03×`**.

---

## Honest Diagnosis: What Paid Off vs. What Still Held Us Back

1. **Conditioning + selective decay (`normuon,cwd,split_qkv`) genuinely beat `muon,slw` at both scales:** equalizing row-wise RMS without breaking the matrix Frobenius norm, orthogonalizing $Q, K, V$ separately, and gating weight decay on update sign delivered `-0.0173 bpb` at `4.72M` (`2.32×` vs AdamW) and `-0.0121 bpb` at `14.16M` (`2.28×` vs AdamW) with virtually zero extra FLOPs.
2. **Smooth depth growth (`grow_smooth`) nudged past `muon,slw` (`1.1725` vs `1.1760`)** and cut tail `p90` (`1.4830` vs `1.4968`), whereas naive `grow` (`1.4810`) slightly trailed AdamW (`1.4777`). Even so, `grow 1.427 -> 2.262` shows that halving residual exit weights still leaves a second-order `O(||g||^2)` jump when a block feeds into its twin.
3. **Why the FLOP-skipping / train-time-capacity tricks (`hybrid_patch`, `moe_kd`, `multirate`, `ns3`) didn't beat `muon,slw`:**
   - `hybrid_patch` slashed the `K=2 -> K=1` switch shock from `5.665` (`patch2`) down to `1.934`, but `276` steps at `seq=256` wasn't enough to repay the compression approximation.
   - `moe_kd` cut `moe_collapse`'s final loss from `1.6057` down to `1.2660 bpb` and recovered the collapse shock (`1.945 -> kd_end@1.359`, paying only `3.6%` teacher FLOPs), proving the nonlinear barrier can be repaired—yet a single 4.7M dense model trained cleanly from step 0 with `Muon` still converged faster per FLOP than collapsing 4 experts late in training.
   - `multirate` got `318` vs `282` steps in `76.9s` vs `79.6s`, but skipping backward on layers 0–2 starves early feature formation in a 6-layer network.
   - `ns3` saved ~3% FLOPs (`288` vs `280` steps) at the cost of `-0.060 bpb`: orthogonalization precision matters.
4. **Why we are at `2.32×` and not `100×`:** `TinyStories` is already clean (`FineWeb-Edu`-like) and `4.72M` dense weights at `281` steps have no long-context bottleneck (`seq=256`) and no noisy-web filtering headroom. The big remaining multipliers in real LLM runs come from **data quality filtering + synthetic rephrasing** (`2.5–7×` over raw web), **FP8/NVFP4 hardware precision** (`1.8–3×`), **large-vocab SuperBPE**, and **systems / cheaper clusters**—not from squeezing past `Muon` alone.

---

## Run the v2 Champion Yourself

```powershell
.\.venv\Scripts\python.exe lab/lab.py --name my_v2_champ --method muon,slw,normuon,cwd,split_qkv --flops 1.5e14 --lr 0.003 --muon_lr 0.03
.\.venv\Scripts\python.exe lab/analyze.py
```
