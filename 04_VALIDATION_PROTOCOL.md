# 04 — Validation protocol: what "no drawbacks" can mean in practice

## Why "0% drawbacks" has to be redefined before it can be tested
- **No experiment can prove a difference is exactly zero.** It can only show the difference is smaller than a margin you choose, at some confidence level. So "no drawback in the slightest" has to become "**no drawback larger than δ**", with δ fixed *before* the runs.
- **"Performance" has many dimensions.** A model can match on MMLU and lose on long-tail facts, multilingual ability, calibration, long context, fine-tunability, or inference cost. Each axis has to be checked.
- **Training cost and inference cost are different.** MoE cuts training FLOPs but raises total parameters (memory). Decide up front whether inference memory counts as a "drawback".

## Pre-registered acceptance criteria (proposal)

| Axis | Metric(s) | Equivalence margin δ (example) |
|---|---|---|
| Language modeling | Held-out perplexity on **unfiltered** web, code, books, multilingual (not just the curated distribution) | ≤ 1% relative |
| Knowledge & reasoning | MMLU, MMLU-Pro, ARC-C, GSM8K, MATH, BBH | ≤ 0.5–1.0 pt each |
| Commonsense / long-tail | HellaSwag, PIQA, WinoGrande, TriviaQA, PopQA (long-tail entities) | ≤ 0.5–1.0 pt |
| Code | HumanEval+, MBPP+ | ≤ 1.0 pt |
| Multilingual | Global-MMLU / FLORES subsets | ≤ 1.0 pt |
| Long context | RULER / needle tests after context extension | ≤ 1.0 pt |
| Calibration & safety | ECE, toxicity/bias suites | no significant regression |
| **Downstream adaptability** | Same SFT/RL recipe on both models, then re-evaluate | ≤ 1.0 pt |
| Inference footprint | Total params, memory, tokens/s at fixed hardware | Declared as accepted trade-off, or matched |

## Statistical procedure
1. **Matched baseline:** same tokenizer and evaluation harness, with compute/tokens set by a fitted scaling law so the baseline is at its *compute-optimal best* (not a strawman).
2. **Seeds:** ≥3 seeds at small scale to estimate run-to-run variance; at large scale, use the small-scale variance plus bootstrap over eval items.
3. **Test:** TOST (two one-sided tests) for equivalence on each axis at α = 0.05, with Holm correction across axes. A lever "passes" only if **all** axes are within δ.
4. **Scaling check:** fit loss vs compute for baseline and treatment at ≥3 scales. Reject levers whose advantage **shrinks** toward the target scale faster than its margin allows (the Wen et al. lesson).
5. **Cost accounting:** report *total* project cost (data generation, teacher inference, ablations, failed runs, engineering), not just final-run GPU-hours (the common "\$5.6M" mistake).

## Common traps this protocol is designed to catch
- Measuring speedup against an **under-tuned AdamW / dense baseline** (inflates gains 1.5–2×).
- Measuring only on the **filtered training distribution** (hides long-tail and diversity loss).
- Reporting **token** savings when FLOP or \$ savings are smaller (Rho-1, rephrasing costs).
- Taking **small-scale speedrun** gains to frontier scale without a scaling check.
- Ignoring that a cheaper-to-train MoE can be **more expensive to serve**.
