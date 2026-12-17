"""
Chinchilla 20D Horizon Study for OpenFrugal-Dense v4 (`F_C = 5.60e+15` FLOPs on Scale S):
  --phase ch_shootout : Horizon-aware growth schedule shootout at 0.50x F_C (~10.2x N_nonemb)
  --phase ch_full     : Full Chinchilla 20.4D runs (base_2023, v1_full, v4_win, fractional sweeps, raw_web control)
  --phase ch_eval     : Full 5-domain TOST + zero-shot + v5_chinchilla_horizon.png + 14_CHINCHILLA_HORIZON_STUDY.md
  --phase all         : Run all Chinchilla phases sequentially

Usage:
  python -m openfrugal.run_v5_chinchilla --phase ch_shootout
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .eval_benchmarks import evaluate_checkpoint
from .model import ModelCfg
from .run_experiments import _baseline_cfg, get_decisions, get_tuned
from .run_v2_grow2d import _scale_s_mc
from .run_v4_frugal import _v4_3d_cfg
from .scale_fit import _load, _load_eval, interp_iso_mult
from .train import RESULTS_DIR, TrainCfg, run_train

F_CHINCHILLA = 5.60e15
WINNER_JSON = os.path.join(RESULTS_DIR, "evals", "chinchilla_winner.json")

HORIZON_SCHEDULES: dict[str, tuple[list[tuple[float, int, int, int]], str]] = {
    "grad_70": ([(0.40, 128, 3, 2), (0.70, 128, 6, 2), (1.0, 256, 6, 4)], "grad_70"),
    "early_40": ([(0.20, 128, 3, 2), (0.40, 128, 6, 2), (1.0, 256, 6, 4)], "grad_40"),
    "early_25": ([(0.12, 128, 3, 2), (0.25, 128, 6, 2), (1.0, 256, 6, 4)], "grad_25"),
}


def _save_winner(sched_key: str, rows: list[dict]) -> dict:
    os.makedirs(os.path.dirname(WINNER_JSON), exist_ok=True)
    stages, hmode = HORIZON_SCHEDULES[sched_key]
    payload = {
        "winner_key": sched_key,
        "head_mode": hmode,
        "stages": stages,
        "shootout": [
            {
                "name": r["cfg"]["name"],
                "mean_5dom_bpb": r["mean_5dom_bpb"],
                "train_seconds": r["train_seconds"],
                "tokens_seen": r["tokens_seen"],
            }
            for r in rows
        ],
    }
    with open(WINNER_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def _load_winner() -> str:
    if os.path.exists(WINNER_JSON):
        with open(WINNER_JSON, "r", encoding="utf-8") as fh:
            return json.load(fh)["winner_key"]
    cands = [
        ("grad_70", _load("ch_v4_grad70_050")),
        ("early_40", _load("ch_v4_early40_050")),
        ("early_25", _load("ch_v4_early25_050")),
    ]
    valid = [(k, r) for k, r in cands if r is not None]
    if valid:
        best_k, _ = min(valid, key=lambda kr: kr[1]["mean_5dom_bpb"])
        _save_winner(best_k, [r for _, r in valid])
        return best_k
    return "early_40"


def phase_ch_shootout(force: bool = False) -> str:
    mc = _scale_s_mc()
    f_half = 0.50 * F_CHINCHILLA
    print(f"\n=== PHASE CH_SHOOTOUT: Scale S Horizon Schedule Shootout (F={f_half:.2e}, ~10.2D) ===", flush=True)

    runs = []
    specs = [
        ("grad_70", "ch_v4_grad70_050"),
        ("early_40", "ch_v4_early40_050"),
        ("early_25", "ch_v4_early25_050"),
    ]
    for key, nm in specs:
        stages, hmode = HORIZON_SCHEDULES[key]
        cfg = _v4_3d_cfg(
            name=nm,
            mc=mc,
            flops=f_half,
            stages=stages,
            corpus="edu_mix_200m",
            anneal_corpus="anneal_mix_50m",
            head_mode=hmode,
            micro_tokens=2048,
            save_ckpt=False,
        )
        runs.append((key, run_train(cfg, force=force)))

    best_key, best_run = min(runs, key=lambda kr: kr[1]["mean_5dom_bpb"])
    _save_winner(best_key, [r for _, r in runs])

    print("\n## Chinchilla 0.50x Shootout Summary")
    print("| Schedule | Name | Tokens Seen | Steps | mean5 bpb | web | edu | code | Train (s) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, r in runs:
        vb = r["val_bpb"]
        print(
            f"| `{key}` | `{r['cfg']['name']}` | {r['tokens_seen']/1e6:.2f}M | {r['steps']} | "
            f"{r['mean_5dom_bpb']:.4f} | {vb['web']:.4f} | {vb['edu']:.4f} | {vb['code']:.4f} | {r['train_seconds']:.1f} |"
        )
    print(f"Selected winning Chinchilla horizon schedule: {best_key} (mean5={best_run['mean_5dom_bpb']:.4f})", flush=True)
    return best_key


def phase_ch_full(force: bool = False) -> list[dict]:
    mc = _scale_s_mc()
    info = get_tuned()
    dec = get_decisions()
    adam_lr = info["best_adam_lr"]
    emb_lr = info["emb_lr"]
    muon_lr = info["best_muon_lr"]
    win_key = _load_winner()
    win_stages, win_hmode = HORIZON_SCHEDULES[win_key]

    print(f"\n=== PHASE CH_FULL: Full Single-Epoch Chinchilla 20.4D Study (F_C={F_CHINCHILLA:.2e}, winner={win_key}) ===", flush=True)

    # 1. Standard 2023 dense baseline on raw_web_200m
    b_cfg = _baseline_cfg("ch_base_2023_100", mc, F_CHINCHILLA, adam_lr, seed=0, save_ckpt=True, micro_tokens=2048)
    b_cfg.corpus = "raw_web_200m"
    r_base = run_train(b_cfg, force=force)

    # 2. Strong modern v1 strict drop-in on edu_mix_200m + anneal_mix_50m
    mc_v1 = _scale_s_mc()
    mc_v1.mlp_type = dec.get("final_mlp", "gelu")
    mc_v1.use_qk_norm = dec.get("final_use_qk_norm", False)
    v1_cfg = TrainCfg(
        name="ch_v1_full_100",
        corpus="edu_mix_200m",
        anneal_corpus="anneal_mix_50m",
        tokenizer="std_bpe_16k",
        seed=0,
        flops=F_CHINCHILLA,
        lr=emb_lr,
        muon_lr=muon_lr,
        opt_type=dec["best_opt"],
        use_cautious_adam=dec["use_cautious_adam"],
        schedule="wsd",
        slw=True,
        grow_zero_id=dec["use_grow_zero_id"],
        micro_tokens=2048,
        save_ckpt=True,
        model=asdict(mc_v1),
    )
    r_v1 = run_train(v1_cfg, force=force)

    # 3. Full 1x winning v4 horizon schedule + fractional sweeps + seed 1
    out_runs = [r_base, r_v1]
    for tag, frac, sd, sc in [
        ("100", 1.0, 0, True),
        ("025", 0.25, 0, True),
        ("0125", 0.125, 0, False),
        ("00625", 0.0625, 0, False),
        ("025_s1", 0.25, 1, False),
    ]:
        out_runs.append(
            run_train(
                _v4_3d_cfg(
                    name=f"ch_v4_win_{tag}",
                    mc=mc,
                    flops=frac * F_CHINCHILLA,
                    stages=win_stages,
                    corpus="edu_mix_200m",
                    anneal_corpus="anneal_mix_50m",
                    seed=sd,
                    head_mode=win_hmode,
                    micro_tokens=2048,
                    save_ckpt=sc,
                ),
                force=force,
            )
        )

    # 4. Pure-algorithmic control on identical unfiltered raw_web_200m (no data curation boost)
    for tag, frac, sc in [("050", 0.50, True), ("025", 0.25, False)]:
        out_runs.append(
            run_train(
                _v4_3d_cfg(
                    name=f"ch_v4_raw_{tag}",
                    mc=mc,
                    flops=frac * F_CHINCHILLA,
                    stages=win_stages,
                    corpus="raw_web_200m",
                    anneal_corpus="",
                    seed=0,
                    head_mode=win_hmode,
                    micro_tokens=2048,
                    save_ckpt=sc,
                ),
                force=force,
            )
        )
    return out_runs


def _plot_chinchilla() -> dict:
    b100 = _load("ch_base_2023_100")
    v1_100 = _load("ch_v1_full_100")
    win_key = _load_winner()
    win050_name = {
        "grad_70": "ch_v4_grad70_050",
        "early_40": "ch_v4_early40_050",
        "early_25": "ch_v4_early25_050",
    }.get(win_key, "ch_v4_early40_050")
    win_pts = [
        (r["cfg"]["flops"], r["mean_5dom_bpb"])
        for r in (_load(n) for n in ("ch_v4_win_00625", "ch_v4_win_0125", "ch_v4_win_025", win050_name, "ch_v4_win_100"))
        if r
    ]
    raw_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("ch_v4_raw_025", "ch_v4_raw_050")) if r]

    mults = {}
    if b100 and win_pts:
        m_b, s_b = interp_iso_mult(b100["cfg"]["flops"], b100["mean_5dom_bpb"], win_pts)
        mults["win_vs_base"] = (m_b, s_b)
    if v1_100 and win_pts:
        m_v1, s_v1 = interp_iso_mult(v1_100["cfg"]["flops"], v1_100["mean_5dom_bpb"], win_pts)
        mults["win_vs_v1"] = (m_v1, s_v1)
    if b100 and raw_pts:
        m_rb, s_rb = interp_iso_mult(b100["cfg"]["flops"], b100["mean_5dom_bpb"], raw_pts)
        mults["raw_vs_base"] = (m_rb, s_rb)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    if win_pts:
        ax1.plot([p[0] for p in win_pts], [p[1] for p in win_pts], "o-", lw=2.2, ms=7, label="OpenFrugal v4 (Curated)")
    if raw_pts:
        ax1.plot([p[0] for p in raw_pts], [p[1] for p in raw_pts], "s--", lw=2.0, ms=6, label="OpenFrugal v4 (Pure Algo on Raw Web)")
    if b100:
        ax1.scatter([b100["cfg"]["flops"]], [b100["mean_5dom_bpb"]], s=100, marker="X", color="tab:red", zorder=5, label=f"Base 2023 1x ({b100['mean_5dom_bpb']:.4f})")
        ax1.axhline(b100["mean_5dom_bpb"], color="tab:red", ls=":", lw=1.2)
    if v1_100:
        ax1.scatter([v1_100["cfg"]["flops"]], [v1_100["mean_5dom_bpb"]], s=95, marker="D", color="tab:purple", zorder=5, label=f"v1 Full 1x ({v1_100['mean_5dom_bpb']:.4f})")
        ax1.axhline(v1_100["mean_5dom_bpb"], color="tab:purple", ls=":", lw=1.2)
    for key, nm in [("grad_70", "ch_v4_grad70_050"), ("early_40", "ch_v4_early40_050"), ("early_25", "ch_v4_early25_050")]:
        rr = _load(nm)
        if rr:
            ax1.scatter([rr["cfg"]["flops"]], [rr["mean_5dom_bpb"]], s=60, alpha=0.8, label=f"Shootout {key} ({rr['mean_5dom_bpb']:.4f})")
    ax1.set_xscale("log")
    ax1.set_xlabel("Training FLOPs (log scale)")
    ax1.set_ylabel("5-Domain Mean Bits-per-Byte (lower = better)")
    ax1.set_title("Scale S Chinchilla 20.4D Scaling (F_C = 5.60e15 FLOPs)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)

    # Panel 2: Horizon comparison (1.3D under-trained vs 20.4D Chinchilla)
    s_b = _load("s_base_2023_s0")
    s_v1 = _load("s_v1_dropin_100")
    s_v4_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("s_v4_full_00625", "s_v4_bf16sr_int8")) if r]
    m_13_b = interp_iso_mult(s_b["cfg"]["flops"], s_b["mean_5dom_bpb"], s_v4_pts)[0] if (s_b and s_v4_pts) else 0.0
    m_13_v1 = interp_iso_mult(s_v1["cfg"]["flops"], s_v1["mean_5dom_bpb"], s_v4_pts)[0] if (s_v1 and s_v4_pts) else 0.0
    m_20_b = mults.get("win_vs_base", (0.0, ""))[0] or 0.0
    m_20_v1 = mults.get("win_vs_v1", (0.0, ""))[0] or 0.0
    m_20_raw = mults.get("raw_vs_base", (0.0, ""))[0] or 0.0

    cats = ["vs Base 2023\n(Curated)", "vs v1 Strong\n(Curated)", "vs Base 2023\n(Pure Algo Raw)"]
    h_13 = [m_13_b or 0.0, m_13_v1 or 0.0, 0.0]
    h_20 = [m_20_b, m_20_v1, m_20_raw]
    x = np.arange(len(cats))
    w = 0.34
    ax2.bar(x[:2] - w / 2, h_13[:2], width=w, label="1.3D Under-Trained Horizon (3.50e14)")
    ax2.bar(x - w * 0.5 * (x == 2) + w * 0.5 * (x < 2), h_20, width=w, label="20.4D Chinchilla Horizon (5.60e15)")
    for i, val in enumerate(h_13[:2]):
        ax2.text(i - w / 2, val + 0.25, f"{val:.2f}x", ha="center", fontsize=8)
    for i, val in enumerate(h_20):
        xp = i if i == 2 else (i + w / 2)
        ax2.text(xp, val + 0.25, f"{val:.2f}x", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Iso-Quality BF16 FLOP Savings Multiplier")
    ax2.set_title("How 3D-Grow Speedup Behaves at True 20D Chinchilla Horizon")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_chinchilla_horizon.png"))
    plt.close(fig)
    return mults


def phase_ch_eval(force: bool = False) -> None:
    print("\n=== PHASE CH_EVAL: Chinchilla 20.4D TOST + Downstream + Parity + Report ===", flush=True)
    ref_r = evaluate_checkpoint("ch_base_2023_100", ref_chunks=None, force=force)
    ref_chunks = ref_r["domain_chunks"]
    for nm in ("ch_v1_full_100", "ch_v4_win_100", "ch_v4_win_025", "ch_v4_raw_050"):
        if os.path.exists(os.path.join(RESULTS_DIR, f"{nm}.json")):
            evaluate_checkpoint(nm, ref_chunks=ref_chunks, force=force)

    mults = _plot_chinchilla()
    print("\n--- Chinchilla 20.4D Iso-Quality Multipliers ---")
    for k, (val, desc) in mults.items():
        print(f"  {k:16s}: {desc}")

    for nm in ("ch_base_2023_100", "ch_v1_full_100", "ch_v4_win_100", "ch_v4_win_025", "ch_v4_raw_050"):
        ev = _load_eval(nm)
        if not ev:
            continue
        ds = ev["downstream"]
        tost_ok = sum(1 for v in ev.get("tost_vs_ref", {}).values() if v.get("noninferior_05"))
        print(
            f"  {nm:18s} | mean5={ev['mean_5dom_bpb']:.4f} | ARC={ds['arc_easy_acc']*100:.1f}% "
            f"HS={ds['hellaswag_acc']*100:.1f}% LAM={ds['lambada_ppl']:.1f}ppl | TOST={tost_ok}/5 | infVRAM={ev['inference']['infer_peak_vram_mb']:.0f}MB"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["ch_shootout", "ch_full", "ch_eval", "all"], default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.phase in ("ch_shootout", "all"):
        phase_ch_shootout(force=args.force)
    if args.phase in ("ch_full", "all"):
        phase_ch_full(force=args.force)
    if args.phase in ("ch_eval", "all"):
        phase_ch_eval(force=args.force)


if __name__ == "__main__":
    main()
