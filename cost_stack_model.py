"""
Monte-Carlo model of how much cheaper pretraining can get when efficiency
levers are stacked.

Each lever is a *cost divisor* (2.0 = halves cost to reach the same quality).
Ranges come from published evidence (see 05_SOURCES.md) and are deliberately
shown as (low, high) because reported gains depend heavily on scale,
baseline tuning, and benchmark choice.

Two important corrections are applied that naive "multiply everything" math
ignores:

1. OVERLAP: levers are not independent. Better data shrinks optimizer gains,
   data filtering and batch selection both attack redundant tokens, etc.
   We model this as an exponent alpha < 1 on the log-product:
       total = exp(alpha * sum(log(divisor_i)))
   alpha = 1.0 means perfect multiplicative stacking (optimistic),
   alpha ~ 0.7-0.85 is realistic given Gundlach et al. 2025.

2. BASELINE & MEMORY CONSTRAINT:
   - Regime 1 ("MoE allowed"): allows deployed Mixture-of-Experts, which cuts
     training FLOPs 3-7x at the cost of much higher final inference VRAM.
   - Regime 2 ("Dense-only, 0 extra final VRAM"): excludes deployed MoE; only
     allows methods whose final inference memory is <= the dense baseline.

Run:  python cost_stack_model.py
"""

from __future__ import annotations

import math
import random
import statistics

# name: (low, high, already_used_in_frontier_recipe_fraction)
LEVERS: dict[str, tuple[float, float, float]] = {
    "low_precision_fp8_fp4":      (1.8, 3.0, 0.45),
    "fine_grained_moe":           (3.0, 7.0, 0.90),
    "data_curation_filtering":    (2.0, 5.0, 0.70),
    "synthetic_rephrasing":       (1.2, 2.5, 0.20),
    "matrix_optimizer_muon":      (1.1, 1.6, 0.30),
    "arch_tweaks_mtp":            (1.1, 1.4, 0.60),
    "model_growth_stacking":      (1.0, 1.5, 0.00),
    "systems_mfu":                (1.2, 1.6, 0.70),
    "hparam_transfer_wsd":        (1.1, 1.5, 0.60),
    "compute_pricing":            (1.5, 3.0, 0.60),
}

# Zero extra final inference memory (no deployed MoE; train-time structures
# must collapse or be discarded before inference).
DENSE_LEVERS: dict[str, tuple[float, float, float]] = {
    "low_precision_fp8_fp4":        (1.8, 3.0, 0.45),
    "data_curation_filtering":      (2.0, 5.0, 0.70),
    "synthetic_rephrasing":         (1.2, 2.5, 0.25),
    # RHO-LOSS / Rho-1 / JEST discounted for general text + proxy scoring cost
    "proxy_data_selection_rholoss": (1.1, 2.0, 0.15),
    # SuperBPE: up to 33% fewer tokens at equal vocab size
    "superbpe_tokenizer":           (1.2, 1.5, 0.10),
    # Patch-level training (Shao et al. ~2x at 370M-2.7B, discounted for scale)
    "patch_level_training":         (1.2, 1.8, 0.05),
    # G_stack (~1.5x) / HyperCloning (2-4x when a smaller sibling exists)
    "model_growth_stack_clone":     (1.2, 2.0, 0.10),
    # Adjusted honestly down after Stage-2 screen showed regression at shallow depth
    "layerdrop_stochastic_depth":   (1.0, 1.05, 0.05),
    "matrix_optimizer_muon":        (1.1, 1.6, 0.35),
    "arch_tweaks_mtp":              (1.1, 1.4, 0.60),
    "systems_mfu":                  (1.2, 1.6, 0.70),
    "hparam_transfer_wsd":          (1.1, 1.5, 0.60),
    # Dollar-only savings: spot/reserved/owned + DiLoCo across cheaper clusters
    "compute_pricing_diloco":       (1.5, 3.0, 0.55),
}


def sample_lever(low: float, high: float) -> float:
    return math.exp(random.uniform(math.log(low), math.log(high)))


def simulate(
    levers: dict[str, tuple[float, float, float]],
    alpha: float,
    baseline: str,
    exclude: set[str] | None = None,
    n: int = 50_000,
) -> list[float]:
    random.seed(0)
    results = []
    for _ in range(n):
        log_sum = 0.0
        for name, (low, high, captured) in levers.items():
            if exclude and name in exclude:
                continue
            g = math.log(sample_lever(low, high))
            if baseline == "frontier":
                g *= (1.0 - captured)
            log_sum += g
        results.append(math.exp(alpha * log_sum))
    return results


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))]


def print_table(title: str, levers: dict[str, tuple[float, float, float]], b_labels: tuple[str, str]) -> None:
    print(f"\n=== {title} ===")
    header = f"{'baseline':<28}{'alpha':>6}{'P10':>9}{'median':>9}{'P90':>9}{'P(>=100x)':>11}"
    print(header)
    print("-" * len(header))
    for baseline, label in zip(("2023", "frontier"), b_labels):
        for alpha in (1.0, 0.85, 0.70):
            r = simulate(levers, alpha, baseline)
            p100 = sum(x >= 100 for x in r) / len(r)
            print(f"{label:<28}{alpha:>6.2f}{pct(r, .10):>8.1f}x{statistics.median(r):>8.1f}x"
                  f"{pct(r, .90):>8.1f}x{p100:>10.0%}")


def main() -> None:
    print("Stacked pretraining cost divisor (higher = cheaper)")
    print_table(
        "MoE allowed (higher final inference VRAM)",
        LEVERS,
        ("2023 dense recipe", "2025 DeepSeek-V3-class"),
    )
    print_table(
        "Dense-only (0 extra final inference VRAM)",
        DENSE_LEVERS,
        ("2023 dense recipe", "2025/26 frontier dense"),
    )

    print("\n=== Dense-only FLOPs-only (excluding compute_pricing_diloco $ savings) ===")
    for baseline, label in [("2023", "2023 dense recipe"), ("frontier", "2025/26 frontier dense")]:
        meds = {
            a: statistics.median(simulate(DENSE_LEVERS, a, baseline, exclude={"compute_pricing_diloco"}))
            for a in (1.0, 0.85, 0.70)
        }
        print(f"  {label:<24}: alpha=1.00 -> {meds[1.0]:.1f}x | alpha=0.85 -> {meds[0.85]:.1f}x | alpha=0.70 -> {meds[0.70]:.1f}x")

    print("\nalpha=1.00 assumes perfect multiplicative stacking (optimistic).")
    print("alpha=0.70-0.85 accounts for overlap between levers (realistic).")


if __name__ == "__main__":
    main()
