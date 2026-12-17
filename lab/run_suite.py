"""
Orchestrates Stages 1-4 of the Frugal Pretraining Lab.

Usage:
  python lab/run_suite.py --stage 1
  python lab/run_suite.py --stage 2
  python lab/run_suite.py --stage 3
  python lab/run_suite.py --stage 4
  python lab/run_suite.py --stage all
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lab  # noqa: E402

RESULTS = lab.RESULTS

ORDERED_METHODS = [
    "baseline",
    "muon",
    "patch_prog",
    "patch2",
    "slw",
    "grow",
    "layerdrop",
    "deepsup",
    "factor",
    "extrap",
    "ema",
    "selbp",
    "rholoss",
    "moe_collapse",
]


def _path(name: str) -> str:
    return os.path.join(RESULTS, f"{name}.json")


def run_if_needed(cfg: lab.RunCfg, force: bool = False) -> dict:
    p = _path(cfg.name)
    if not force and os.path.exists(p):
        with open(p, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        print(f"[{cfg.name}] cached bpb={d['final_bpb']:.4f} p90={d['final_p90_bpb']:.4f}", flush=True)
        return d
    return lab.run(cfg)


def load_json(name: str) -> dict:
    with open(_path(name), "r", encoding="utf-8") as fh:
        return json.load(fh)


def run_stage1(force: bool = False) -> dict:
    print("\n=== STAGE 1: Fair LR Tuning (F=1.0e14) ===", flush=True)
    f1 = 1.0e14
    adam_grid = [
        ("s1_adam_1e3", 1e-3),
        ("s1_adam_3e3", 3e-3),
        ("s1_adam_6e3", 6e-3),
        ("s1_adam_1e2", 1e-2),
    ]
    adam_res = []
    for name, lr in adam_grid:
        cfg = lab.RunCfg(name=name, method="baseline", flops=f1, lr=lr)
        r = run_if_needed(cfg, force=force)
        adam_res.append((lr, r["final_bpb"], r["train_seconds"]))

    best_adam_lr, best_adam_bpb, sample_s = min(adam_res, key=lambda x: x[1])
    emb_lr_for_muon = min(6e-3, best_adam_lr)

    muon_grid = [
        ("s1_muon_015", 0.015),
        ("s1_muon_030", 0.030),
    ]
    muon_res = []
    for name, mlr in muon_grid:
        cfg = lab.RunCfg(name=name, method="muon", flops=f1, lr=emb_lr_for_muon, muon_lr=mlr)
        r = run_if_needed(cfg, force=force)
        muon_res.append((mlr, r["final_bpb"], r["train_seconds"]))
    best_muon_lr, best_muon_bpb, _ = min(muon_res, key=lambda x: x[1])

    # Adaptive budget scaling if baseline > 60s at 1.0e14
    slow_wall = any(t > 60.0 for _, _, t in adam_res)
    f2 = 1.5e14 if slow_wall else 2.0e14
    f4 = 3.0e14 if slow_wall else 4.0e14

    info = {
        "best_adam_lr": best_adam_lr,
        "best_adam_bpb": best_adam_bpb,
        "best_muon_lr": best_muon_lr,
        "best_muon_bpb": best_muon_bpb,
        "emb_lr_for_muon": emb_lr_for_muon,
        "f2": f2,
        "f4": f4,
        "max_s1_train_s": max(t for _, _, t in adam_res),
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "tuned_lrs.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    print(f"Tuned LRs: adam={best_adam_lr} (bpb={best_adam_bpb:.4f}), "
          f"muon={best_muon_lr} (bpb={best_muon_bpb:.4f}), F2={f2:.2e}, F4={f4:.2e}", flush=True)
    return info


def get_tuned() -> dict:
    p = os.path.join(RESULTS, "tuned_lrs.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return run_stage1(force=False)


def run_stage2(force: bool = False) -> dict[str, dict]:
    info = get_tuned()
    f2 = info["f2"]
    print(f"\n=== STAGE 2: 14-Method Controlled Screen (F={f2:.2e}) ===", flush=True)
    out = {}
    for m in ORDERED_METHODS:
        lr = info["emb_lr_for_muon"] if m == "muon" else info["best_adam_lr"]
        cfg = lab.RunCfg(
            name=f"s2_{m}",
            method=m,
            seed=0,
            flops=f2,
            lr=lr,
            muon_lr=info["best_muon_lr"],
        )
        out[m] = run_if_needed(cfg, force=force)
    return out


def _interp_iso_mult(f_target: float, target_bpb: float, points: list[tuple[float, float]]) -> float | None:
    """points: list of (flops, final_bpb) sorted by flops ascending. Returns M = f_target / f_cross."""
    pts = sorted(points, key=lambda x: x[0])
    # Check if lowest flop run already beats target_bpb (lower bpb is better)
    if pts[0][1] <= target_bpb:
        return f_target / pts[0][0]
    if pts[-1][1] > target_bpb:
        return None
    for (f0, b0), (f1, b1) in zip(pts[:-1], pts[1:]):
        if b0 >= target_bpb >= b1 and b0 != b1:
            t = (b0 - target_bpb) / (b0 - b1)
            log_f = math.log(f0) + t * (math.log(f1) - math.log(f0))
            return f_target / math.exp(log_f)
    return None


def run_stage3(force: bool = False) -> dict:
    info = get_tuned()
    f2 = info["f2"]
    print(f"\n=== STAGE 3: Stacking & Empirical Overlap (F2={f2:.2e}) ===", flush=True)

    base0 = load_json("s2_baseline")
    base_bpb = base0["final_bpb"]
    base_p90 = base0["final_p90_bpb"]

    candidates = []
    for m in ORDERED_METHODS:
        if m == "baseline":
            continue
        r = load_json(f"s2_{m}")
        db = base_bpb - r["final_bpb"]
        dp90 = r["final_p90_bpb"] - base_p90
        if db >= 0.008 and dp90 <= 0.0:
            candidates.append((m, db, r["final_bpb"]))

    # If both patch_prog and patch2 qualify, keep only the stronger one
    patch_cands = [c for c in candidates if c[0] in ("patch_prog", "patch2")]
    if len(patch_cands) > 1:
        stronger = max(patch_cands, key=lambda x: x[1])[0]
        candidates = [c for c in candidates if c[0] not in ("patch_prog", "patch2") or c[0] == stronger]

    candidates.sort(key=lambda x: x[1], reverse=True)
    winners = [c[0] for c in candidates]
    if not winners:
        # Fallback to top-2 positive methods if threshold wasn't met
        pos = []
        for m in ORDERED_METHODS:
            if m == "baseline":
                continue
            r = load_json(f"s2_{m}")
            pos.append((m, base_bpb - r["final_bpb"]))
        pos.sort(key=lambda x: x[1], reverse=True)
        winners = [m for m, d in pos[:2] if d > 0] or ["muon"]

    stack_str = ",".join(winners)
    print(f"Selected winners ({len(winners)}): {stack_str}", flush=True)

    # Seed 1 baseline for noise check
    run_if_needed(
        lab.RunCfg(name="s3_base_seed1", method="baseline", seed=1, flops=f2, lr=info["best_adam_lr"]),
        force=force,
    )

    def make_stack_cfg(name: str, method_str: str, flops_val: float, seed: int = 0) -> lab.RunCfg:
        has_muon = "muon" in method_str.split(",")
        lr = info["emb_lr_for_muon"] if has_muon else info["best_adam_lr"]
        return lab.RunCfg(
            name=name,
            method=method_str,
            seed=seed,
            flops=flops_val,
            lr=lr,
            muon_lr=info["best_muon_lr"],
        )

    s100 = run_if_needed(make_stack_cfg("s3_stack_100", stack_str, f2, seed=0), force=force)
    s100_s1 = run_if_needed(make_stack_cfg("s3_stack_seed1", stack_str, f2, seed=1), force=force)
    s050 = run_if_needed(make_stack_cfg("s3_stack_050", stack_str, 0.5 * f2, seed=0), force=force)
    s025 = run_if_needed(make_stack_cfg("s3_stack_025", stack_str, 0.25 * f2, seed=0), force=force)
    pts = [(0.25 * f2, s025["final_bpb"]), (0.5 * f2, s050["final_bpb"]), (f2, s100["final_bpb"])]
    if s025["final_bpb"] <= base_bpb:
        s0125 = run_if_needed(make_stack_cfg("s3_stack_0125", stack_str, 0.125 * f2, seed=0), force=force)
        pts.insert(0, (0.125 * f2, s0125["final_bpb"]))

    best_stack_str = stack_str
    best_stack_bpb = s100["final_bpb"]
    # Check if full stack underperformed best single method -> ablate top3
    best_single_m = max(candidates, key=lambda x: x[1])[0] if candidates else winners[0]
    best_single_bpb = load_json(f"s2_{best_single_m}")["final_bpb"]
    if len(winners) > 3 and s100["final_bpb"] > best_single_bpb:
        top3_str = ",".join(winners[:3])
        print(f"Full stack ({s100['final_bpb']:.4f}) > best single ({best_single_bpb:.4f}); testing top3={top3_str}", flush=True)
        t100 = run_if_needed(make_stack_cfg("s3_stack_top3_100", top3_str, f2, seed=0), force=force)
        t050 = run_if_needed(make_stack_cfg("s3_stack_top3_050", top3_str, 0.5 * f2, seed=0), force=force)
        if t100["final_bpb"] < best_stack_bpb:
            best_stack_str = top3_str
            best_stack_bpb = t100["final_bpb"]
    elif len(winners) > 3:
        # Also test top3 if moe_collapse or grow was included and we want a clean subset check
        top3_str = ",".join(winners[:3])
        t100 = run_if_needed(make_stack_cfg("s3_stack_top3_100", top3_str, f2, seed=0), force=force)
        t050 = run_if_needed(make_stack_cfg("s3_stack_top3_050", top3_str, 0.5 * f2, seed=0), force=force)
        if t100["final_bpb"] < best_stack_bpb:
            best_stack_str = top3_str
            best_stack_bpb = t100["final_bpb"]

    w_info = {
        "winners": winners,
        "stack_str": stack_str,
        "best_stack_str": best_stack_str,
        "best_stack_bpb": best_stack_bpb,
        "s100_seed0_bpb": s100["final_bpb"],
        "s100_seed1_bpb": s100_s1["final_bpb"],
        "iso_mult_full": _interp_iso_mult(f2, base_bpb, pts),
    }
    with open(os.path.join(RESULTS, "winners.json"), "w", encoding="utf-8") as fh:
        json.dump(w_info, fh, indent=2)
    print(f"Stage 3 complete. best_stack={best_stack_str} bpb={best_stack_bpb:.4f} "
          f"iso_mult_full={w_info['iso_mult_full']}", flush=True)
    return w_info


def run_stage4(force: bool = False):
    info = get_tuned()
    w_path = os.path.join(RESULTS, "winners.json")
    with open(w_path, "r", encoding="utf-8") as fh:
        w_info = json.load(fh)
    f4 = info["f4"]
    best_stack = w_info["best_stack_str"]
    mc4 = asdict(lab.ModelCfg(vocab=256, d=384, n_layer=8, n_head=6, seq=256))

    lr_scale = 256.0 / 384.0
    adam_lr_4 = info["best_adam_lr"] * lr_scale
    emb_lr_4 = info["emb_lr_for_muon"] * lr_scale
    muon_lr_4 = info["best_muon_lr"] * (lr_scale ** 0.5)
    has_muon = "muon" in best_stack.split(",")
    stack_lr_4 = emb_lr_4 if has_muon else adam_lr_4

    print(f"\n=== STAGE 4: 3x Scale Transfer (d=384, L=8, F4={f4:.2e}, stack={best_stack}) ===", flush=True)
    b4 = run_if_needed(
        lab.RunCfg(name="s4_base_100", method="baseline", flops=f4, lr=adam_lr_4, model=mc4),
        force=force,
    )
    s4_100 = run_if_needed(
        lab.RunCfg(name="s4_stack_100", method=best_stack, flops=f4, lr=stack_lr_4, muon_lr=muon_lr_4, model=mc4),
        force=force,
    )
    s4_050 = run_if_needed(
        lab.RunCfg(name="s4_stack_050", method=best_stack, flops=0.5 * f4, lr=stack_lr_4, muon_lr=muon_lr_4, model=mc4),
        force=force,
    )
    if s4_050["final_bpb"] <= b4["final_bpb"]:
        run_if_needed(
            lab.RunCfg(name="s4_stack_025", method=best_stack, flops=0.25 * f4, lr=stack_lr_4, muon_lr=muon_lr_4, model=mc4),
            force=force,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="all", choices=["1", "2", "3", "4", "all"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage in ("1", "all"):
        run_stage1(force=args.force)
    if args.stage in ("2", "all"):
        run_stage2(force=args.force)
    if args.stage in ("3", "all"):
        run_stage3(force=args.force)
    if args.stage in ("4", "all"):
        run_stage4(force=args.force)


if __name__ == "__main__":
    main()
