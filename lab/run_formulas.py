"""
Benchmarks 8 new zero-extra-inference-memory mathematical formulas on top of the
current champion stack (muon,slw).

Usage:
  python lab/run_formulas.py --round 1
  python lab/run_formulas.py --round 2
  python lab/run_formulas.py --round 3
  python lab/run_formulas.py --round all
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

ROUND1_CANDIDATES = [
    ("f1_normuon_cwd", "muon,slw,normuon,cwd,split_qkv"),
    ("f1_ns3", "muon,slw,ns3"),
    ("f1_grow_smooth", "muon,slw,grow_smooth"),
    ("f1_multirate", "muon,slw,multirate"),
    ("f1_mtp_drop", "muon,slw,mtp_drop"),
    ("f1_ent_reweight", "muon,slw,ent_reweight"),
    ("f1_hybrid_patch", "muon,slw,hybrid_patch"),
    ("f1_moe_kd", "muon,slw,moe_kd"),
]


def _path(name: str) -> str:
    return os.path.join(RESULTS, f"{name}.json")


def load_json(name: str) -> dict:
    with open(_path(name), "r", encoding="utf-8") as fh:
        return json.load(fh)


def run_if_needed(cfg: lab.RunCfg, force: bool = False) -> dict:
    p = _path(cfg.name)
    if not force and os.path.exists(p):
        with open(p, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        print(f"[{cfg.name}] cached bpb={d['final_bpb']:.4f} p90={d['final_p90_bpb']:.4f}", flush=True)
        return d
    return lab.run(cfg)


def get_tuned() -> dict:
    return load_json("tuned_lrs")


def interp_iso_mult(f_target: float, target_bpb: float, points: list[tuple[float, float]]) -> tuple[float | None, str]:
    pts = sorted(points, key=lambda x: x[0])
    if not pts:
        return None, "n/a"
    if pts[0][1] <= target_bpb:
        val = f_target / pts[0][0]
        return val, f">{val:.2f}x"
    if pts[-1][1] > target_bpb:
        return None, f"<1.00x (best {pts[-1][1]:.4f} > {target_bpb:.4f})"
    for (f0, b0), (f1, b1) in zip(pts[:-1], pts[1:]):
        if b0 >= target_bpb >= b1 and b0 != b1:
            t = (b0 - target_bpb) / (b0 - b1)
            log_f = math.log(f0) + t * (math.log(f1) - math.log(f0))
            val = f_target / math.exp(log_f)
            return val, f"{val:.2f}x"
    return None, "n/a"


def run_round1(force: bool = False) -> list[dict]:
    info = get_tuned()
    f2 = info["f2"]
    print(f"\n=== ROUND 1: 8 New Formulas vs muon+slw (F2={f2:.2e}) ===", flush=True)
    out = []
    for name, method_str in ROUND1_CANDIDATES:
        cfg = lab.RunCfg(
            name=name,
            method=method_str,
            seed=0,
            flops=f2,
            lr=info["emb_lr_for_muon"],
            muon_lr=info["best_muon_lr"],
        )
        out.append(run_if_needed(cfg, force=force))
    return out


def _merge_method_tokens(method_strs: list[str]) -> str:
    tokens = ["muon", "slw"]
    for ms in method_strs:
        for tok in ms.split(","):
            tok = tok.strip()
            if tok and tok not in tokens:
                tokens.append(tok)
    return ",".join(tokens)


def run_round2(force: bool = False) -> dict:
    info = get_tuned()
    f2 = info["f2"]
    s2_base = load_json("s2_baseline")
    s3_v1 = load_json("s3_stack_100")
    v1_bpb = s3_v1["final_bpb"]
    v1_p90 = s3_v1["final_p90_bpb"]

    print(f"\n=== ROUND 2: Stacking Formula Winners (vs v1 muon,slw={v1_bpb:.4f}, p90={v1_p90:.4f}) ===", flush=True)
    qual = []
    for name, method_str in ROUND1_CANDIDATES:
        r = load_json(name)
        db = v1_bpb - r["final_bpb"]
        if db >= 0.005 and r["final_p90_bpb"] <= v1_p90:
            qual.append((name, method_str, db, r["final_bpb"]))

    qual.sort(key=lambda x: x[2], reverse=True)
    if not qual:
        w_info = {"qualifying": [], "best_champ_str": None}
        with open(os.path.join(RESULTS, "formula_winners.json"), "w", encoding="utf-8") as fh:
            json.dump(w_info, fh, indent=2)
        print("No new formula beat muon,slw by >= 0.005 bpb without p90 regression. Skipping Round 2 stacking.", flush=True)
        return w_info

    champ_str = _merge_method_tokens([q[1] for q in qual])
    print(f"Qualifying ({len(qual)}): {[q[0] for q in qual]} -> merged={champ_str}", flush=True)

    def make_cfg(name: str, m_str: str, flops_val: float, seed: int = 0) -> lab.RunCfg:
        return lab.RunCfg(
            name=name,
            method=m_str,
            seed=seed,
            flops=flops_val,
            lr=info["emb_lr_for_muon"],
            muon_lr=info["best_muon_lr"],
        )

    c100 = run_if_needed(make_cfg("f2_champ_100", champ_str, f2, seed=0), force=force)
    cs1 = run_if_needed(make_cfg("f2_champ_seed1", champ_str, f2, seed=1), force=force)
    c075 = run_if_needed(make_cfg("f2_champ_075", champ_str, 0.75 * f2, seed=0), force=force)
    c050 = run_if_needed(make_cfg("f2_champ_050", champ_str, 0.50 * f2, seed=0), force=force)
    c025 = run_if_needed(make_cfg("f2_champ_025", champ_str, 0.25 * f2, seed=0), force=force)
    pts = [
        (0.25 * f2, c025["final_bpb"]),
        (0.50 * f2, c050["final_bpb"]),
        (0.75 * f2, c075["final_bpb"]),
        (f2, c100["final_bpb"]),
    ]
    if c050["final_bpb"] <= v1_bpb:
        c035 = run_if_needed(make_cfg("f2_champ_035", champ_str, 0.35 * f2, seed=0), force=force)
        pts.append((0.35 * f2, c035["final_bpb"]))
        pts.sort(key=lambda x: x[0])

    best_champ_str = champ_str
    best_champ_bpb = c100["final_bpb"]
    best_single_bpb = min(q[3] for q in qual)
    if len(qual) >= 2 and c100["final_bpb"] > best_single_bpb:
        top2_str = _merge_method_tokens([q[1] for q in qual[:2]])
        print(f"Full merged ({c100['final_bpb']:.4f}) > best single ({best_single_bpb:.4f}); testing top2={top2_str}", flush=True)
        t100 = run_if_needed(make_cfg("f2_top2_100", top2_str, f2, seed=0), force=force)
        run_if_needed(make_cfg("f2_top2_050", top2_str, 0.50 * f2, seed=0), force=force)
        if t100["final_bpb"] < best_champ_bpb:
            best_champ_str = top2_str
            best_champ_bpb = t100["final_bpb"]

    m_vs_adam, d_adam = interp_iso_mult(f2, s2_base["final_bpb"], pts)
    m_vs_v1, d_v1 = interp_iso_mult(f2, v1_bpb, pts)
    w_info = {
        "qualifying": [{"name": q[0], "method": q[1], "delta_vs_v1": q[2], "final_bpb": q[3]} for q in qual],
        "champ_str": champ_str,
        "best_champ_str": best_champ_str,
        "best_champ_bpb": best_champ_bpb,
        "f2_champ_seed0_bpb": c100["final_bpb"],
        "f2_champ_seed1_bpb": cs1["final_bpb"],
        "iso_mult_vs_adamw": m_vs_adam,
        "iso_desc_vs_adamw": d_adam,
        "iso_mult_vs_v1": m_vs_v1,
        "iso_desc_vs_v1": d_v1,
    }
    with open(os.path.join(RESULTS, "formula_winners.json"), "w", encoding="utf-8") as fh:
        json.dump(w_info, fh, indent=2)
    print(f"Round 2 complete: best_champ={best_champ_str} bpb={best_champ_bpb:.4f} | "
          f"vs AdamW: {d_adam} | vs v1(muon,slw): {d_v1}", flush=True)
    return w_info


def run_round3(force: bool = False):
    w_path = os.path.join(RESULTS, "formula_winners.json")
    if not os.path.exists(w_path):
        print("formula_winners.json missing; run round 2 first.", flush=True)
        return
    with open(w_path, "r", encoding="utf-8") as fh:
        w_info = json.load(fh)
    best_champ = w_info.get("best_champ_str")
    if not best_champ:
        print("No formula winners; skipping Round 3 scale check.", flush=True)
        return

    info = get_tuned()
    f4 = info["f4"]
    s4_base = load_json("s4_base_100")
    s4_v1 = load_json("s4_stack_100")
    mc4 = asdict(lab.ModelCfg(vocab=256, d=384, n_layer=8, n_head=6, seq=256))
    lr_scale = 256.0 / 384.0
    lr4 = info["emb_lr_for_muon"] * lr_scale
    mlr4 = info["best_muon_lr"] * (lr_scale ** 0.5)

    print(f"\n=== ROUND 3: 3x Scale Check (14.16M, F4={f4:.2e}, champ={best_champ}) ===", flush=True)
    r100 = run_if_needed(lab.RunCfg(name="f3_scale_100", method=best_champ, flops=f4, lr=lr4, muon_lr=mlr4, model=mc4), force=force)
    r075 = run_if_needed(lab.RunCfg(name="f3_scale_075", method=best_champ, flops=0.75 * f4, lr=lr4, muon_lr=mlr4, model=mc4), force=force)
    r050 = run_if_needed(lab.RunCfg(name="f3_scale_050", method=best_champ, flops=0.50 * f4, lr=lr4, muon_lr=mlr4, model=mc4), force=force)
    pts = [(0.50 * f4, r050["final_bpb"]), (0.75 * f4, r075["final_bpb"]), (f4, r100["final_bpb"])]
    if r050["final_bpb"] <= s4_base["final_bpb"]:
        r025 = run_if_needed(lab.RunCfg(name="f3_scale_025", method=best_champ, flops=0.25 * f4, lr=lr4, muon_lr=mlr4, model=mc4), force=force)
        pts.insert(0, (0.25 * f4, r025["final_bpb"]))

    _, d_adam = interp_iso_mult(f4, s4_base["final_bpb"], pts)
    _, d_v1 = interp_iso_mult(f4, s4_v1["final_bpb"], pts)
    print(f"Round 3 complete: 14.16M iso-quality vs s4_base={d_adam} | vs s4_v1(muon,slw)={d_v1}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=str, default="all", choices=["1", "2", "3", "all"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.round in ("1", "all"):
        run_round1(force=args.force)
    if args.round in ("2", "all"):
        run_round2(force=args.force)
    if args.round in ("3", "all"):
        run_round3(force=args.force)


if __name__ == "__main__":
    main()
