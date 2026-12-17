# 02 — Cost stack analysis: can the levers multiply to 100×?

Model: [cost_stack_model.py](cost_stack_model.py) (Monte-Carlo, log-uniform over each lever's realistic range from [01_TECHNIQUE_CATALOG.md](01_TECHNIQUE_CATALOG.md)).

## Two corrections that naive "multiply everything" math leaves out

1. **Overlap (α).** The levers are not independent. Cleaner data shrinks optimizer gains, MoE and data filtering both go after "wasted capacity", and tricks tuned at small scale fade at large scale. Gundlach et al. (2025) found that stacking small-scale ablations of historical innovations **explains only a small part** of the measured historical progress, and that many gains depend on scale. We model this as `total = exp(α · Σ log(gainᵢ))`:
   α = 1.0 is perfect stacking (optimistic); α ≈ 0.7–0.85 is realistic.
2. **Baseline.** "100× cheaper" only means something next to a named baseline:
   - **2023 recipe:** dense Llama-2-style model, BF16, AdamW + cosine LR, lightly filtered CommonCrawl, ~40% MFU, on-demand cloud.
   - **2025 frontier-efficient recipe:** DeepSeek-V3-class (fine-grained MoE, FP8, curated data, MTP, strong systems). Most levers are already used.

## Results (50,000 samples per row)

| Baseline | α | P10 | Median | P90 | P(≥100×) |
|---|---|---|---|---|---|
| 2023 dense recipe | 1.00 | 223× | 443× | 887× | 100% |
| 2023 dense recipe | 0.85 | 99× | 178× | 322× | 90% |
| 2023 dense recipe | 0.70 | 44× | 71× | 116× | 19% |
| 2025 DeepSeek-V3-class | 1.00 | 7.7× | 10.9× | 15.3× | 0% |
| 2025 DeepSeek-V3-class | 0.85 | 5.7× | 7.6× | 10.2× | 0% |
| 2025 DeepSeek-V3-class | 0.70 | 4.2× | 5.3× | 6.8× | 0% |

```mermaid
flowchart LR
    A["2023 dense recipe<br/>cost = 100"] -->|"MoE 3-7x"| B["~20"]
    B -->|"Data curation + rephrasing 2.5-10x"| C["~4"]
    C -->|"FP8/FP4 + MFU 2-5x"| D["~1"]
    D -->|"Muon, arch, growth, muP/WSD 1.3-3x"| E["~0.5"]
    E -->|"Procurement 1.5-3x"| F["~0.25"]
    F -.->|"minus overlap α≈0.7-0.85"| G["realistic: 1/70 to 1/180 of 2023 cost"]
```

## How to read this

- **Compared with a 2023-style recipe, 100× is plausible** — the median lands at about 70–180× once overlap is counted. This mostly repeats what the field has already done between 2023 and 2025 (DeepSeek-V3, nanochat).
- **Compared with today's best open recipe, 100× is not supported by any evidence.** What's left to gain is about **4–11×**, and about half of that comes from hardware (FP4 on Blackwell) and cheaper procurement rather than new algorithms.
- About **1.5–3× of the total is just money** (spot/reserved/owned GPUs); it doesn't reduce FLOPs.
- These ranges are judgement calls drawn from the papers. Change `LEVERS` in the script to test your own assumptions.

## The "0% drawbacks" problem in numbers

Every lever in the stack has at least one trade-off listed in the catalog. The two biggest contributors also carry the biggest ones:

| Lever | Share of the log-gain (2023 baseline) | Main unavoidable trade-off |
|---|---|---|
| Fine-grained MoE | ~25% | 5–20× more total parameters → more memory and serving complexity |
| Data curation + rephrasing | ~28% | Gains are uneven across benchmarks; diversity / long-tail risk |
| Low precision (FP8→FP4) | ~15% | Needs new hardware; small numeric gap, more engineering risk |

So "100× cheaper **and** strictly no drawbacks of any kind" asks for something no published recipe, open or closed, has shown. The realistic goal is **"~100× cheaper than a 2023 baseline, with no *statistically detectable* quality loss on a pre-registered evaluation suite, at an accepted cost in total parameters and engineering complexity"** — see [04_VALIDATION_PROTOCOL.md](04_VALIDATION_PROTOCOL.md).

Next: [03_PROPOSED_RECIPE.md](03_PROPOSED_RECIPE.md)
