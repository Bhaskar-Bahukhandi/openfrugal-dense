# 14 — Chinchilla `20.4D` Horizon Study (`F_C = 5.60e+15` FLOPs)

*Executed via [openfrugal/data.py](openfrugal/data.py) (`--chinchilla200m`) and [openfrugal/run_v5_chinchilla.py](openfrugal/run_v5_chinchilla.py). Verified across 12 Chinchilla-horizon runs (single-seed `seed=0` at `1.00×`/`0.50×`, 2 seeds at `0.25×`; 162 runs at that stage in [openfrugal/scale_fit.py](openfrugal/scale_fit.py), `failures=0`, `state_dict_match == True`, `470 MB` identical final inference VRAM).*

---

## 1. Experimental Purpose & Disjoint `210M+`-Token Streaming Setup

All prior `v1–v4` runs (`8.91M–125.83M`) operated in the under-trained FLOP regime (`1.3D`–`5D`). To test how progressive growth and low-precision `v4` optimization hold up at longer horizons, we ran a Chinchilla-length study on Scale S (`8.91M` total / `4.72M` non-embedding parameters) at $F_C = 5.60\times 10^{15}$ FLOPs (`96.24M` dense baseline tokens = **`20.4 × N_nonemb`**).

We streamed uint16 shards from HuggingFace parquet shard index `[1:]`, disjoint from shard `[0]` used for `val_web`, `val_edu`, and curation seeds:
- `raw_web_200m.bin`: **`210,395,507` tokens** (`FineWeb`)
- `edu_mix_200m.bin`: **`210,727,907` tokens** (`60.2%` `FineWeb-Edu` / `39.8%` `FineWeb`)
- `anneal_mix_50m.bin`: **`55,027,390` tokens** (`FineWeb-Edu`, `score >= 3.5`)

Because `ch_base_2023_100` (`96.24M` tokens, `0.46×` pass) and `ch_v1_full_100` (`105.50M` tokens) consume fewer tokens than the shard length, they remain single-epoch; by contrast, smaller Stage-0/1 `3D-Grow` models process more tokens per FLOP, so `ch_v4_win_100` (`559.84M` tokens) makes `~2.4×` passes over its curriculum shards (within Muennighoff et al.'s $\le 4\times$ safe repeat regime and evaluated on disjoint holdouts).

---

## 2. Mid-Horizon (`0.50× F_C = 2.80e+15`, `~10.2D`) Schedule Shootout

| Schedule | Stage Splits & Vocab | Tokens Seen | Steps | `mean5` bpb | `web` | `edu` | `wiki` | `code` | `stories` | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`grad_70`** (`ch_v4_grad70_050`) | `0.40 / 0.70 / 1.00` | `279.94M` | `17,086` | **`1.7366`** | **`1.6047`** | **`1.3978`** | `1.7553` | **`2.4715`** | **`1.4537`** | `3,994.0s` |
| `early_40` (`ch_v4_early40_050`) | `0.20 / 0.40 / 1.00` | `178.16M` | `10,874` | `1.7503` | `1.6194` | `1.4111` | `1.7694` | `2.4723` | `1.4792` | `3,325.2s` |
| `early_25` (`ch_v4_early25_050`) | `0.12 / 0.25 / 1.00` | `130.56M` | `7,969` | `1.7537` | `1.6229` | `1.4167` | **`1.7509`** | `2.4842` | `1.4939` | `2,696.5s` |

- **`grad_70` won** on `mean5` (`1.7366` vs `1.7503` / `1.7537`), showing that even at `~10D`, keeping `70%` of FLOPs in `(d/2, L/2) -> (d/2, L)` + sampled vocab still beats compressing early growth down to `25%`–`40%`.

---

## 3. Full Chinchilla `20.4D` Results (`F_C = 5.60e+15`)

![Chinchilla 20.4D Horizon Study](results/openfrugal/v5_chinchilla_horizon.png)

### Validation BPB, Stability, & Timing
| Run | Corpus / Config | Tokens | Steps | `mean5` bpb | `web` | `edu` | `wiki` | `code` | `stories` | Train (s) | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ch_base_2023_100`** | `raw_web_200m` (Cosine, AdamW) | `96.24M` | `5,874` | **`1.6912`** | **`1.4945`** | `1.3998` | **`1.7078`** | `2.5303` | **`1.3239`** | **`1,995.2s`** | `1,224 MB` |
| `ch_v1_full_100` | `edu_mix + anneal_mix` (`v1`) | `105.50M` | `6,439` | `1.7180` | `1.5953` | `1.3762` | `1.7281` | `2.4259` | `1.4644` | `2,232.8s` | `1,230 MB` |
| **`ch_v4_win_100`** | `edu_mix + anneal_mix` (`v4`, `grad_70`) | `559.84M` | **`34,170`** | `1.6976` | `1.5806` | **`1.3621`** | `1.7187` | **`2.4086`** | `1.4181` | `7,891.0s` | **`1,139 MB`** |
| `ch_v4_win_025` | `0.25× F_C` (`seed 0`) | `139.97M` | `8,543` | `1.7777` | `1.6242` | `1.4266` | `1.8023` | `2.5597` | `1.4759` | `2,075.4s` | `1,139 MB` |
| `ch_v4_win_025_s1` | `0.25× F_C` (`seed 1`) | `139.97M` | `8,543` | `1.7790` | `1.6259` | `1.4300` | `1.7990` | `2.5597` | `1.4805` | `1,779.2s` | `1,139 MB` |
| `ch_v4_win_0125` | `0.125× F_C` | `69.99M` | `4,272` | `1.8186` | `1.6489` | `1.4645` | `1.8361` | `2.6252` | `1.5180` | `1,092.6s` | `1,139 MB` |
| `ch_v4_win_00625` | `0.0625× F_C` | `35.01M` | `2,137` | `1.8611` | `1.6881` | `1.5129` | `1.8818` | `2.6780` | `1.5447` | `519.0s` | `1,139 MB` |
| `ch_v4_raw_050` | **Pure-algo control** (`raw_web_200m`, `0.50×`) | `279.90M` | `17,084` | `1.7290` | `1.5406` | `1.4452` | `1.7613` | `2.5259` | `1.3721` | `3,454.2s` | `1,139 MB` |
| `ch_v4_raw_025` | Pure-algo control (`raw_web_200m`, `0.25×`)* | `139.95M` | `8,542` | `1.7941` | `1.5742` | `1.4800` | `1.8236` | `2.6735` | `1.4192` | `5,787.4s`* | `1,139 MB` |

*\*Note: `ch_v4_raw_025` suffered laptop thermal throttling during its wall-clock window (`677.5 ms/step` vs `208–243 ms/step` on unthrottled `ch_v4_win_025`/`s1`, `1,779–2,075s`), so its wall-clock should not be compared as an architectural speed baseline.*

### Zero-Shot Downstream & One-Sided Welch Non-Inferiority (NI) at `20.4D`
| Checkpoint | `mean5` bpb | `ARC-Easy` | `HellaSwag` | `LAMBADA` ppl (`acc`) | NI vs `ch_base` | Final Infer VRAM |
|---|---:|---:|---:|---|---|---:|
| `ch_base_2023_100` | **`1.6912`** | `34.0%` | **`33.0%`** | **`2,379.9`** (`7.6%`) | ref | `470 MB` |
| `ch_v1_full_100` | `1.7180` | `34.8%` | `29.6%` | `6,621.7` (`5.0%`) | `2/5` (`edu`, `code`) | `470 MB` |
| **`ch_v4_win_100`** | `1.6976` | **`36.8%`** | `32.4%` | `4,320.3` (`7.2%`) | `2/5` (`edu`, `code`) | `470 MB` |
| `ch_v4_win_025` | `1.7777` | `34.6%` | `31.8%` | `6,894.9` (`4.8%`) | `0/5` | `470 MB` |
| `ch_v4_raw_050` | `1.7291` | `31.4%` | `32.8%` | `3,193.8` (`7.2%`) | `0/5` | `470 MB` |

---

## 4. Key Findings from the Chinchilla Horizon Test

1. **Long-Horizon Stability of `BF16-SR` + `8-bit FP32-Scale` + `grad_70` Over `34,170` Steps:**
   - `ch_v4_win_100` ran `34,170` optimizer steps (`559.84M` tokens) without divergence, maintained `0.0000`–`+0.0001 bpb` growth-transition parity (`s1: 1.6613->1.6613`, `s2: 1.6268->1.6269`), had low seed variance (`0.25×`: `1.7777` vs `1.7790`), and beat `ch_v1_full_100` across all 5 domains (`1.44×` iso-quality BF16 FLOP savings vs `v1`, `ARC-Easy` `36.8%` vs `34.8%`, `LAMBADA` `4,320` vs `6,622 ppl`).
2. **Horizon-Dependent Data Distribution Inversion (`anneal_mix` Tax at `20.4D`):**
   - At `1.3D` under-trained (`3.50e+14`), `edu_mix + anneal_mix` improved every domain.
   - At `20.4D` (`5.60e+15`), switching the final 25% of training onto `100%` academic `FineWeb-Edu` (`score >= 3.5`) boosted `edu` (`1.3621` vs `1.3998`), `code` (`2.4086` vs `2.5303`), and `ARC-Easy` (`36.8%` vs `34.0%`), **but penalized `web` (`1.5806` vs `1.4945`), `stories` (`1.4181` vs `1.3239`), and `LAMBADA` (`4,320` vs `2,380`)** relative to `raw_web_200m`. Notably, `ch_v4_raw_050` (unfiltered `raw_web_200m` at half FLOPs) scored `mean5=1.7290` (`web=1.5406`, `stories=1.3721`), outperforming `ch_v4_grad70_050` (`1.7366`) at `0.50× F_C`.
3. **Why FLOP Speedups Compress from Under-Trained (`14.2×`) to Chinchilla `20.4D` (`1.44×` vs `v1`, `<1×` vs `raw_web_200m`):**
   - In the under-trained regime (`1.3D`), spending `70%` of FLOPs at `(d/2, L/2)` + sampled softmax multiplies token throughput (`~6.6×` more tokens/FLOP), yielding large `14.16×–17.0×` gains.
   - Once the baseline itself reaches Chinchilla `20.4D` (`96.2M` tokens on `8.91M`), the tiny `~0.6M`-non-emb Stage-0 model hits its capacity ceiling well before `280M` tokens, compressing pure `v4`-over-`v1` savings from `2.86×–5.32×` (`1.3D`) to **`1.44×` (`20.4D`)** — and in Python/PyTorch without custom kernels, `34,170` small steps took `7,891s` vs `1,995s` for `5,874` dense steps. This directly motivates fused Triton kernels and shorter `grad_70` / larger-backbone (`1B+`) regimes for future cluster validation.
