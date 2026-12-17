"""
Comprehensive benchmark suite for OpenFrugal-Dense v1 checkpoints:
  1. 5 held-out domains (web, edu, wiki, code, stories) in exact bits-per-byte
  2. 95% bootstrap CIs + TOST non-inferiority tests vs. reference baseline
  3. 3 zero-shot downstream benchmarks (ARC-Easy, HellaSwag, LAMBADA)
  4. 4 tokenizer robustness probes (double_space, typo_swap, upper_20, code_indent)
  5. Inference throughput (tokens/s, decoded MB/s) and peak inference VRAM

Usage:
  python -m openfrugal.eval_benchmarks --names s_base_2023_s0 s_v1_full_100 --ref s_base_2023_s0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import EVAL_DIR, RAW_DIR, load_tokenizer
from .model import GPT, ModelCfg
from .train import CKPT_DIR, RESULTS_DIR, VAL_DOMAINS, evaluate_domain_bpb, get_val_shard

EVAL_OUT_DIR = os.path.join(RESULTS_DIR, "evals")


def _load_ckpt(name: str, device: torch.device) -> tuple[GPT, dict, object]:
    p = os.path.join(CKPT_DIR, f"{name}.pt")
    blob = torch.load(p, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]
    mc = ModelCfg(**cfg["model"])
    mc.use_grad_ckpt = False
    model = GPT(mc).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    tok = load_tokenizer(cfg["tokenizer"])
    return model, cfg, tok


@torch.no_grad()
def _score_continuations(
    model: GPT,
    tok,
    prefix: str,
    continuations: list[str],
    seq_max: int,
    device: torch.device,
) -> list[tuple[float, float, bool]]:
    """Return [(sum_nll, byte_norm_nll, exact_greedy_match), ...] for each continuation."""
    ctx_ids = tok.encode(prefix)
    seqs = []
    spans = []
    byte_lens = []
    for cont in continuations:
        c_ids = tok.encode(cont)
        if not c_ids:
            c_ids = [0]
        full = ctx_ids + c_ids
        if len(full) > seq_max + 1:
            keep_ctx = max(16, seq_max + 1 - len(c_ids))
            full = ctx_ids[-keep_ctx:] + c_ids
            full = full[-(seq_max + 1):]
        ctx_len = len(full) - len(c_ids)
        seqs.append(full)
        spans.append((ctx_len, len(full), c_ids))
        byte_lens.append(max(1, len(cont.encode("utf-8"))))

    max_len = max(len(s) for s in seqs)
    inp = torch.zeros((len(seqs), max_len - 1), dtype=torch.long, device=device)
    for idx, s in enumerate(seqs):
        inp[idx, :len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long, device=device)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(inp)  # (B, max_len - 1, V)
    log_probs = F.log_softmax(logits.float(), dim=-1)

    res = []
    for idx, ((ctx_len, tot_len, c_ids), blen) in enumerate(zip(spans, byte_lens)):
        # Target token at position j in `full` (j >= ctx_len) is predicted from input pos j-1
        nll = 0.0
        exact = True
        for offset, tid in enumerate(c_ids):
            pos = ctx_len + offset - 1
            lp = log_probs[idx, pos, tid].item()
            nll -= lp
            if int(logits[idx, pos].argmax().item()) != tid:
                exact = False
        res.append((nll, nll / blen, exact))
    return res


@torch.no_grad()
def eval_downstream(model: GPT, tok, seq_max: int, device: torch.device) -> dict:
    # 1. ARC-Easy
    with open(os.path.join(EVAL_DIR, "eval_arc_easy.json"), "r", encoding="utf-8") as fh:
        arc_items = json.load(fh)
    arc_ok = 0
    for it in arc_items:
        scores = _score_continuations(
            model, tok, f"Question: {it['question']}\nAnswer:",
            [f" {c}" for c in it["choices"]], seq_max, device,
        )
        pred = int(np.argmin([s[1] for s in scores]))
        if pred == it["answer_idx"]:
            arc_ok += 1

    # 2. HellaSwag
    with open(os.path.join(EVAL_DIR, "eval_hellaswag.json"), "r", encoding="utf-8") as fh:
        hs_items = json.load(fh)
    hs_ok = 0
    for it in hs_items:
        scores = _score_continuations(
            model, tok, it["ctx"],
            [f" {e}" for e in it["endings"]], seq_max, device,
        )
        pred = int(np.argmin([s[1] for s in scores]))
        if pred == it["label"]:
            hs_ok += 1

    # 3. LAMBADA
    with open(os.path.join(EVAL_DIR, "eval_lambada.json"), "r", encoding="utf-8") as fh:
        lam_items = json.load(fh)
    lam_nlls = []
    lam_ok = 0
    for it in lam_items:
        sc = _score_continuations(model, tok, it["prefix"], [it["target"]], seq_max, device)[0]
        lam_nlls.append(min(30.0, sc[0]))
        if sc[2]:
            lam_ok += 1

    return {
        "arc_easy_acc": arc_ok / len(arc_items),
        "hellaswag_acc": hs_ok / len(hs_items),
        "lambada_acc": lam_ok / len(lam_items),
        "lambada_ppl": float(math.exp(sum(lam_nlls) / len(lam_nlls))),
    }


def _perturb_double_space(txt: str, seed: int = 42) -> str:
    rng = random.Random(seed)
    return "".join(("  " if ch == " " and rng.random() < 0.25 else ch) for ch in txt)


def _perturb_typo_swap(txt: str, seed: int = 42) -> str:
    rng = random.Random(seed)
    parts = re.split(r"([A-Za-z]+)", txt)
    for i in range(1, len(parts), 2):
        w = parts[i]
        if len(w) >= 4 and rng.random() < 0.05:
            pos = rng.randint(1, len(w) - 2)
            parts[i] = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
    return "".join(parts)


def _perturb_upper_lines(txt: str, seed: int = 42) -> str:
    rng = random.Random(seed)
    return "".join((ln.upper() if rng.random() < 0.20 else ln) for ln in txt.splitlines(keepends=True))


def _perturb_code_indent(txt: str, seed: int = 42) -> str:
    rng = random.Random(seed)
    out = []
    for ln in txt.splitlines(keepends=True):
        if ln.strip() and rng.random() < 0.25:
            out.append("  " + ln)
        else:
            out.append(ln)
    return "".join(out)


@torch.no_grad()
def eval_robustness(model: GPT, tok, seq: int, device: torch.device) -> dict:
    with open(os.path.join(RAW_DIR, "val_web.txt"), "r", encoding="utf-8") as fh:
        web_256 = fh.read(256_000)
    with open(os.path.join(RAW_DIR, "val_code.txt"), "r", encoding="utf-8") as fh:
        code_256 = fh.read(256_000)

    probes = {
        "clean_web": web_256,
        "double_space": _perturb_double_space(web_256),
        "typo_swap": _perturb_typo_swap(web_256),
        "upper_20": _perturb_upper_lines(web_256),
        "clean_code": code_256,
        "code_indent": _perturb_code_indent(code_256),
    }
    res = {}
    for pname, ptxt in probes.items():
        ids = np.array(tok.encode(ptxt), dtype=np.uint16)
        mb, _, _ = evaluate_domain_bpb(model, ids, tok.token_byte_lengths, seq, device, max_tokens=131_072)
        res[pname] = mb
    return res


@torch.no_grad()
def bench_inference(model: GPT, tok, val_web_ids: np.ndarray, seq: int, device: torch.device) -> dict:
    sample_ids = val_web_ids[:131_072]
    bpt = float(tok.token_byte_lengths[sample_ids].mean())
    dummy = torch.randint(0, model.c.vocab, (8, seq), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(30):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    toks_per_s = (30 * 8 * seq) / max(1e-6, dt)
    bytes_per_s = toks_per_s * bpt
    inf_vram = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
    return {
        "web_bytes_per_token": bpt,
        "infer_tokens_per_s": toks_per_s,
        "infer_mb_per_s": bytes_per_s / 1e6,
        "infer_peak_vram_mb": inf_vram,
    }


def tost_noninferiority(treat_chunks: list[float], base_chunks: list[float], rel_margin: float = 0.01) -> dict:
    a = np.asarray(treat_chunks, dtype=np.float64)
    b = np.asarray(base_chunks, dtype=np.float64)
    diff = float(a.mean() - b.mean())
    delta = float(rel_margin * b.mean())
    se = float(math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    z = (diff - delta) / max(1e-12, se)
    p_noninf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    rng = np.random.default_rng(0)
    idx_a = rng.integers(0, len(a), size=(1000, len(a)))
    boot = a[idx_a].mean(axis=1)
    ci95 = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    return {
        "diff_vs_ref": diff,
        "margin_delta": delta,
        "p_noninf": p_noninf,
        "noninferior_05": bool(p_noninf < 0.05),
        "ci95": ci95,
    }


def evaluate_checkpoint(name: str, ref_chunks: dict[str, list[float]] | None = None, force: bool = False) -> dict:
    os.makedirs(EVAL_OUT_DIR, exist_ok=True)
    out_p = os.path.join(EVAL_OUT_DIR, f"{name}.json")
    if not force and os.path.exists(out_p):
        with open(out_p, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, tok = _load_ckpt(name, device)
    seq = model.c.seq
    tok_name = cfg["tokenizer"]

    domain_bpb = {}
    domain_p90 = {}
    domain_chunks = {}
    tost = {}
    for dom in VAL_DOMAINS:
        val_ids = get_val_shard(tok_name, dom)
        mb, pb, chunks = evaluate_domain_bpb(model, val_ids, tok.token_byte_lengths, seq, device, max_tokens=262_144)
        domain_bpb[dom] = mb
        domain_p90[dom] = pb
        domain_chunks[dom] = chunks
        if ref_chunks is not None and dom in ref_chunks:
            tost[dom] = tost_noninferiority(chunks, ref_chunks[dom], rel_margin=0.01)

    downstream = eval_downstream(model, tok, seq, device)
    robustness = eval_robustness(model, tok, seq, device)
    inf = bench_inference(model, tok, get_val_shard(tok_name, "web"), seq, device)

    res = {
        "name": name,
        "tokenizer": tok_name,
        "params_total": model.n_params_total(),
        "params_nonemb": model.n_params_nonemb(),
        "domain_bpb": domain_bpb,
        "domain_p90": domain_p90,
        "mean_5dom_bpb": float(sum(domain_bpb.values()) / len(VAL_DOMAINS)),
        "tost_vs_ref": tost,
        "downstream": downstream,
        "robustness": robustness,
        "inference": inf,
        "domain_chunks": domain_chunks,
    }
    # Save light JSON (omit bulky raw chunks in main file, or keep? 5*512 floats is only ~40 KB, totally fine!)
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(
        f"[eval:{name}] mean5={res['mean_5dom_bpb']:.4f} | ARC={downstream['arc_easy_acc']*100:.1f}% "
        f"HS={downstream['hellaswag_acc']*100:.1f}% LAM={downstream['lambada_ppl']:.1f}ppl | "
        f"inf={inf['infer_mb_per_s']:.2f}MB/s vram={inf['infer_peak_vram_mb']:.0f}MB",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--ref", type=str, default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ref_chunks = None
    if args.ref:
        ref_res = evaluate_checkpoint(args.ref, ref_chunks=None, force=args.force)
        ref_chunks = ref_res["domain_chunks"]
    for n in args.names:
        if n == args.ref:
            continue
        evaluate_checkpoint(n, ref_chunks=ref_chunks, force=args.force)


if __name__ == "__main__":
    main()
