"""Kaggle GPU Kernel 2: Universal Llama-3/Qwen Scale M+ (~25M total / 12.6M non-emb)
True Single-Epoch Chinchilla 20D Study (F_C = 2.00e+16 FLOPs) on T4 x 2.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict


def _setup_repo() -> str:
    work_repo = "/kaggle/working/repo"
    if not os.path.isdir(work_repo):
        src_root = None
        for root, dirs, _files in os.walk("/kaggle/input"):
            if "openfrugal" in dirs and os.path.isdir(os.path.join(root, "openfrugal")):
                src_root = root
                break
        assert src_root is not None, f"Could not find openfrugal in /kaggle/input: {os.listdir('/kaggle/input')}"
        shutil.copytree(src_root, work_repo)
    os.chdir(work_repo)
    if work_repo not in sys.path:
        sys.path.insert(0, work_repo)
    return work_repo


def _llama_scale_mc():
    from openfrugal.model import ModelCfg

    return ModelCfg(
        vocab=16384,
        d=384,
        n_layer=8,
        n_head=8,
        n_kv_head=2,  # 4:1 GQA
        seq=512,
        mlp_type="swiglu",
        use_qk_norm=True,
        use_learned_rmsnorm=True,
        tie_embeddings=False,
    )


def _run_job(name: str, precision: str) -> dict:
    from openfrugal.train import TrainCfg, run_train

    F_C = 2.00e16
    mc = _llama_scale_mc()
    stages = [
        {"until_frac": 0.40, "d": 192, "n_layer": 4, "n_head": 4, "n_kv_head": 1},
        {"until_frac": 0.70, "d": 192, "n_layer": 8, "n_head": 4, "n_kv_head": 1},
        {"until_frac": 1.00, "d": 384, "n_layer": 8, "n_head": 8, "n_kv_head": 2},
    ]

    if name == "l_llama_base_2023_100":
        cfg = TrainCfg(
            name=name,
            corpus="raw_web_200m",
            tokenizer="std_bpe_16k",
            seed=0,
            flops=F_C,
            batch_tokens=32768,
            micro_tokens=8192,
            lr=1e-3,
            opt_type="adamw",
            adam_wd=0.1,
            schedule="cosine",
            precision=precision,
            save_ckpt=True,
            model=asdict(mc),
        )
    else:
        parts = name.split("_")
        # l_llama_v6_{track}_{frac_tag}
        track = parts[3]  # "raw" or "bal"
        frac_map = {"100": 1.0, "050": 0.50, "025": 0.25}
        frac = frac_map[parts[4]]
        is_bal = (track == "bal")
        cfg = TrainCfg(
            name=name,
            corpus=("edu_mix_200m" if is_bal else "raw_web_200m"),
            mix_corpus=("raw_web_200m" if is_bal else ""),
            mix_corpus_prob=(0.50 if is_bal else 0.0),
            anneal_corpus=("anneal_mix_50m" if is_bal else ""),
            anneal_mix_prob=(0.50 if is_bal else 1.0),
            tokenizer="std_bpe_16k",
            seed=0,
            flops=frac * F_C,
            batch_tokens=16384,
            stage01_batch_tokens=32768,
            stage01_batch_end_frac=0.70,
            micro_tokens=8192,
            lr=1e-3,
            muon_lr=0.02,
            muon_wd=0.05,
            opt_type="polar",
            use_cautious_adam=True,
            normuon=True,
            cwd=True,
            split_qkv=True,
            ns_steps=5,
            ademamix_alpha=1.0,
            ademamix_beta3=0.999,
            ademamix_t_alpha=500,
            use_lawa=True,
            lawa_start_frac=0.70,
            lawa_every_steps=20,
            schedule="wsd",
            warmup_frac=0.02,
            cooldown_frac=0.25,
            slw=True,
            grow2d_mode="hadamard_zero",
            grow2d_stages_json=json.dumps(stages),
            grow2d_transport=True,
            grow2d_dynamic_lr=True,
            grow2d_sym_noise=0.05,
            grow2d_rewarm_frac=0.02,
            v3_head_mode="grad_70",
            precision=precision,
            bf16_weights=(precision == "bf16"),
            bf16_sr=False,
            opt_state_bits=32,
            fused_backward=False,
            save_ckpt=True,
            model=asdict(mc),
        )
    return run_train(cfg, force=False)


def main() -> None:
    _setup_repo()
    if "--worker_jobs" in sys.argv:
        idx = sys.argv.index("--worker_jobs")
        precision = sys.argv[idx + 1]
        jobs = sys.argv[idx + 2 :]
        for j in jobs:
            _run_job(j, precision)
        return

    import torch
    from openfrugal.data import prepare_chinchilla_200m_shards
    from openfrugal.eval_benchmarks import eval_downstream, tost_noninferiority, bench_inference
    from openfrugal.model import GPT, assert_state_dict_parity
    from openfrugal.scale_fit import _load, interp_iso_mult
    from openfrugal.train import RESULTS_DIR, CKPT_DIR, VAL_DOMAINS, evaluate_domain_bpb, get_val_shard
    from openfrugal.data import load_tokenizer

    n_gpu = torch.cuda.device_count()
    cap = torch.cuda.get_device_capability(0)
    precision = "bf16" if cap[0] >= 8 else "fp16"
    print(f"Kaggle GPUs={n_gpu} | GPU0={torch.cuda.get_device_name(0)} cap={cap} | precision={precision}", flush=True)

    # 1. Stream 210M+ disjoint Chinchilla shards (~3-5 min)
    prepare_chinchilla_200m_shards(force=False)

    # 2. Dispatch across 2 GPUs if available (l_llama_base_2023_100 is already cached)
    g0_jobs = ["l_llama_base_2023_100", "l_llama_v6_bal_100", "l_llama_v6_bal_050", "l_llama_v6_bal_025"]
    g1_jobs = ["l_llama_v6_raw_100", "l_llama_v6_raw_050"]

    t_all = time.time()
    if n_gpu >= 2:
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
        p0 = subprocess.Popen([sys.executable, __file__, "--worker_jobs", precision, *g0_jobs], env=env0)
        p1 = subprocess.Popen([sys.executable, __file__, "--worker_jobs", precision, *g1_jobs], env=env1)
        rc0, rc1 = p0.wait(), p1.wait()
        assert rc0 == 0 and rc1 == 0, f"Worker failed: rc0={rc0}, rc1={rc1}"
    else:
        for j in g0_jobs + g1_jobs:
            _run_job(j, precision)
    print(f"All 6 Llama-3 Chinchilla 20D runs finished in {(time.time()-t_all)/60.0:.1f} min!", flush=True)

    # 3. Full paired TOST + downstream + inference parity evaluation
    device = torch.device("cuda:0")
    ref_mc = _llama_scale_mc()
    tok = load_tokenizer("std_bpe_16k")

    def _eval_ckpt(nm: str, ref_chunks=None):
        blob = torch.load(os.path.join(CKPT_DIR, f"{nm}.pt"), map_location="cpu", weights_only=False)
        mc = type(ref_mc)(**blob["cfg"]["model"])
        mc.use_grad_ckpt = False
        m = GPT(mc).to(device)
        m.load_state_dict(blob["model"])
        m.eval()
        assert assert_state_dict_parity(m, ref_mc)
        dom_bpb, dom_chunks, tost = {}, {}, {}
        for dom in VAL_DOMAINS:
            val_ids = get_val_shard("std_bpe_16k", dom)
            mb, _, chunks = evaluate_domain_bpb(
                m, val_ids, tok.token_byte_lengths, mc.seq, device,
                max_tokens=262_144, amp_dtype=(torch.float16 if precision == "fp16" else torch.bfloat16), use_amp=True,
            )
            dom_bpb[dom] = mb
            dom_chunks[dom] = chunks
            if ref_chunks is not None:
                tost[dom] = tost_noninferiority(chunks, ref_chunks[dom], rel_margin=0.01)
        ds = {}
        try:
            ds = eval_downstream(m, tok, mc.seq, device)
        except Exception as exc:
            ds = {"error": str(exc)[:180]}
        inf = bench_inference(m, tok, get_val_shard("std_bpe_16k", "web"), mc.seq, device)
        return {"domain_bpb": dom_bpb, "domain_chunks": dom_chunks, "mean5": sum(dom_bpb.values()) / 5.0, "tost_vs_ref": tost, "downstream": ds, "inference": inf}

    ref_ev = _eval_ckpt("l_llama_base_2023_100", ref_chunks=None)
    evals = {"l_llama_base_2023_100": {k: v for k, v in ref_ev.items() if k != "domain_chunks"}}
    for nm in ["l_llama_v6_bal_100", "l_llama_v6_raw_100", "l_llama_v6_bal_050", "l_llama_v6_raw_050", "l_llama_v6_bal_025"]:
        ev = _eval_ckpt(nm, ref_chunks=ref_ev["domain_chunks"])
        evals[nm] = {k: v for k, v in ev.items() if k != "domain_chunks"}

    base_r = _load("l_llama_base_2023_100")
    bal_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("l_llama_v6_bal_025", "l_llama_v6_bal_050", "l_llama_v6_bal_100")) if r]
    raw_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("l_llama_v6_raw_050", "l_llama_v6_raw_100")) if r]
    mult_bal = interp_iso_mult(base_r["cfg"]["flops"], base_r["mean_5dom_bpb"], bal_pts)
    mult_raw = interp_iso_mult(base_r["cfg"]["flops"], base_r["mean_5dom_bpb"], raw_pts)

    runs_compact = {}
    for nm in ["l_llama_base_2023_100", "l_llama_v6_bal_100", "l_llama_v6_raw_100", "l_llama_v6_bal_050", "l_llama_v6_raw_050", "l_llama_v6_bal_025"]:
        r = _load(nm)
        runs_compact[nm] = {
            "flops": r["cfg"]["flops"],
            "tokens_seen": r["tokens_seen"],
            "steps": r["steps"],
            "params_total": r["params_total"],
            "params_nonemb": r["params_nonemb"],
            "mean_5dom_bpb": r["mean_5dom_bpb"],
            "val_bpb": r["val_bpb"],
            "train_seconds": r["train_seconds"],
            "peak_vram_mb": r["peak_vram_mb"],
            "lawa_used": r.get("lawa_used", False),
            "state_dict_match": r.get("state_dict_match", True),
            "curve": r["curve"],
        }

    summary = {
        "precision": precision,
        "gpu_count": n_gpu,
        "mult_bal_vs_base": mult_bal,
        "mult_raw_vs_base": mult_raw,
        "runs": runs_compact,
        "evals": evals,
    }
    out_sum = "/kaggle/working/v6_kaggle_chinchilla_summary.json"
    with open(out_sum, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    for nm in ["l_llama_base_2023_100", "l_llama_v6_bal_100", "l_llama_v6_raw_100", "l_llama_v6_bal_050", "l_llama_v6_raw_050", "l_llama_v6_bal_025"]:
        src_j = os.path.join(RESULTS_DIR, f"{nm}.json")
        if os.path.exists(src_j):
            shutil.copy2(src_j, f"/kaggle/working/{nm}.json")
    for heavy_dir in (os.path.join("/kaggle/working/repo/data/openfrugal/shards"), CKPT_DIR):
        if os.path.exists(heavy_dir):
            shutil.rmtree(heavy_dir, ignore_errors=True)
    print("MULT_BAL:", mult_bal, "| MULT_RAW:", mult_raw, flush=True)
    for nm, ev in evals.items():
        tost = ev.get("tost_vs_ref", {})
        t_str = f"{sum(1 for v in tost.values() if v.get('noninferior_05'))}/{len(tost)}" if tost else "ref"
        ds = ev.get("downstream", {})
        print(f"  {nm:24s} mean5={ev['mean5']:.4f} ARC={ds.get('arc_easy_acc',0)*100:.1f}% HS={ds.get('hellaswag_acc',0)*100:.1f}% LAM={ds.get('lambada_ppl',0):.1f} TOST={t_str}", flush=True)


if __name__ == "__main__":
    main()
