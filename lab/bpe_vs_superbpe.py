"""
Bonus zero-inference-memory experiment: Standard BPE vs SuperBPE (cross-space superwords)
at FIXED vocabulary size V = 1024 (identical model parameters and inference VRAM).

Evaluates:
  1. Compression ratio (bytes / token) and token savings (%)
  2. True bits-per-byte (bpb) on clean validation text at matched training FLOPs
  3. Robustness probes on noisy text: doubled spaces, word typos, uppercase lines
  4. Inference throughput (decoded bytes / sec at fixed batch shape)
  5. Exact state_dict_match == True between std_bpe and super_bpe models

Usage:
  python lab/bpe_vs_superbpe.py
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lab  # noqa: E402

DATA_DIR = os.path.join(HERE, "..", "data")
RESULTS = lab.RESULTS

PRETOK_RE = re.compile(rb" ?\S+|\s+")


class ByteBPE:
    """Minimal lossless byte-level BPE with optional two-phase SuperBPE merges."""

    def __init__(self, merges: list[tuple[int, int, int]], phase1_count: int, super_mode: bool):
        self.merges = merges  # list of (a, b, new_id) in order
        self.phase1_count = phase1_count
        self.super_mode = super_mode
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b, nid in merges:
            assert nid == len(self.vocab)
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.p1_ranks = {(a, b): (idx, nid) for idx, (a, b, nid) in enumerate(merges[:phase1_count])}
        self.p2_ranks = {(a, b): (idx, nid) for idx, (a, b, nid) in enumerate(merges[phase1_count:])}
        self._p1_cache: dict[bytes, tuple[int, ...]] = {}

    @staticmethod
    def _apply_ranks(ids: list[int], ranks: dict[tuple[int, int], tuple[int, int]]) -> list[int]:
        if len(ids) < 2 or not ranks:
            return ids
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                info = ranks.get(pair)
                if info is not None and (best_rank is None or info[0] < best_rank):
                    best_rank = info[0]
                    best_pair = pair
            if best_pair is None:
                break
            new_id = ranks[best_pair][1]
            out = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def _encode_pretok_p1(self, tok: bytes) -> tuple[int, ...]:
        cached = self._p1_cache.get(tok)
        if cached is not None:
            return cached
        res = tuple(self._apply_ranks(list(tok), self.p1_ranks))
        self._p1_cache[tok] = res
        return res

    def encode(self, data: bytes) -> list[int]:
        if not self.super_mode:
            out: list[int] = []
            for m in PRETOK_RE.finditer(data):
                out.extend(self._encode_pretok_p1(m.group(0)))
            return out

        # SuperBPE: phase-1 per pre-token, then phase-2 across word boundaries within each line
        out = []
        lines = data.splitlines(keepends=True)
        line_cache: dict[bytes, list[int]] = {}
        for line in lines:
            c = line_cache.get(line)
            if c is not None:
                out.extend(c)
                continue
            p1_ids: list[int] = []
            for m in PRETOK_RE.finditer(line):
                p1_ids.extend(self._encode_pretok_p1(m.group(0)))
            p2_ids = self._apply_ranks(p1_ids, self.p2_ranks)
            if len(line_cache) < 20000:
                line_cache[line] = p2_ids
            out.extend(p2_ids)
        return out

    def decode(self, ids: list[int]) -> bytes:
        return b"".join(self.vocab[i] for i in ids)

    def to_dict(self) -> dict:
        return {
            "merges": self.merges,
            "phase1_count": self.phase1_count,
            "super_mode": self.super_mode,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ByteBPE":
        return cls([tuple(x) for x in d["merges"]], d["phase1_count"], d["super_mode"])


def _count_pairs_freq(word_seqs: dict[tuple[int, ...], int]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for seq, freq in word_seqs.items():
        for i in range(len(seq) - 1):
            p = (seq[i], seq[i + 1])
            counts[p] = counts.get(p, 0) + freq
    return counts


def _merge_freq_table(word_seqs: dict[tuple[int, ...], int], pair: tuple[int, int], new_id: int) -> dict[tuple[int, ...], int]:
    out: dict[tuple[int, ...], int] = {}
    a, b = pair
    for seq, freq in word_seqs.items():
        if len(seq) < 2:
            out[seq] = out.get(seq, 0) + freq
            continue
        new_seq = []
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                new_seq.append(new_id)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        t = tuple(new_seq)
        out[t] = out.get(t, 0) + freq
    return out


def train_tokenizers(train_sample: bytes, total_merges: int = 768, split_at: int = 384) -> tuple[ByteBPE, ByteBPE]:
    cache_path = os.path.join(DATA_DIR, f"bpe_v{256 + total_merges}.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return ByteBPE.from_dict(d["std"]), ByteBPE.from_dict(d["super"])

    t0 = time.time()
    # Build pre-token frequency table
    word_seqs: dict[tuple[int, ...], int] = {}
    for m in PRETOK_RE.finditer(train_sample):
        seq = tuple(m.group(0))
        word_seqs[seq] = word_seqs.get(seq, 0) + 1

    std_merges: list[tuple[int, int, int]] = []
    cur_seqs = dict(word_seqs)
    for step in range(total_merges):
        counts = _count_pairs_freq(cur_seqs)
        if not counts:
            break
        pair = max(counts.items(), key=lambda kv: kv[1])[0]
        nid = 256 + step
        std_merges.append((pair[0], pair[1], nid))
        cur_seqs = _merge_freq_table(cur_seqs, pair, nid)

    # SuperBPE shares first `split_at` merges, then relaxes whitespace boundary over lines
    p1_merges = std_merges[:split_at]
    p1_tok = ByteBPE(p1_merges, phase1_count=split_at, super_mode=False)

    line_seqs: dict[tuple[int, ...], int] = {}
    for line in train_sample.splitlines(keepends=True):
        ids = tuple(p1_tok.encode(line))
        line_seqs[ids] = line_seqs.get(ids, 0) + 1

    super_merges = list(p1_merges)
    cur_lines = dict(line_seqs)
    for step in range(split_at, total_merges):
        counts = _count_pairs_freq(cur_lines)
        if not counts:
            break
        pair = max(counts.items(), key=lambda kv: kv[1])[0]
        nid = 256 + step
        super_merges.append((pair[0], pair[1], nid))
        cur_lines = _merge_freq_table(cur_lines, pair, nid)

    std_tok = ByteBPE(std_merges, phase1_count=total_merges, super_mode=False)
    sup_tok = ByteBPE(super_merges, phase1_count=split_at, super_mode=True)

    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump({"std": std_tok.to_dict(), "super": sup_tok.to_dict()}, fh)
    print(f"Trained std_bpe & super_bpe (V={256+total_merges}) in {time.time() - t0:.1f}s", flush=True)
    return std_tok, sup_tok


def perturb_double_space(data: bytes, seed: int = 42) -> bytes:
    rng = random.Random(seed)
    out = bytearray()
    for b in data:
        out.append(b)
        if b == 32 and rng.random() < 0.25:
            out.append(32)
    return bytes(out)


def perturb_typo_swap(data: bytes, seed: int = 42) -> bytes:
    rng = random.Random(seed)
    text = data.decode("utf-8", errors="replace")
    parts = re.split(r"([A-Za-z]+)", text)
    for i in range(1, len(parts), 2):
        w = parts[i]
        if len(w) >= 4 and rng.random() < 0.05:
            pos = rng.randint(1, len(w) - 2)
            parts[i] = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
    return "".join(parts).encode("utf-8")


def perturb_upper_lines(data: bytes, seed: int = 42) -> bytes:
    rng = random.Random(seed)
    lines = data.splitlines(keepends=True)
    out = []
    for ln in lines:
        if rng.random() < 0.20:
            out.append(ln.upper())
        else:
            out.append(ln)
    return b"".join(out)


@torch.no_grad()
def eval_true_bpb(model: lab.GPT, tok: ByteBPE, raw_bytes: bytes, seq: int, device: torch.device) -> tuple[float, int]:
    ids = tok.encode(raw_bytes)
    n_chunks = (len(ids) - 1) // seq
    assert n_chunks >= 1, "Validation slice too short"
    ids_used = ids[: n_chunks * seq + 1]
    target_ids = ids_used[1:]
    exact_bytes = sum(len(tok.vocab[i]) for i in target_ids)

    t = torch.tensor(ids_used, dtype=torch.long)
    x_chunks = torch.stack([t[i * seq:(i + 1) * seq + 1] for i in range(n_chunks)])

    model.eval()
    total_nats = 0.0
    bsz = 32
    for i in range(0, n_chunks, bsz):
        xb = x_chunks[i:i + bsz].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss_sum = model(xb[:, :-1], xb[:, 1:], reduction="sum").item()
        total_nats += loss_sum
    model.train()
    bpb = total_nats / (exact_bytes * math.log(2))
    return bpb, len(ids)


def train_and_eval_tok(name: str, tok: ByteBPE, train_bytes: bytes, val_clean: bytes,
                       val_probes: dict[str, bytes], lr: float, flops_budget: float,
                       device: torch.device) -> tuple[dict, lab.GPT]:
    t0 = time.time()
    train_ids = tok.encode(train_bytes)
    enc_s = time.time() - t0
    compression = len(train_bytes) / len(train_ids)
    train_t = torch.tensor(train_ids, dtype=torch.long)

    mc = lab.ModelCfg(vocab=len(tok.vocab), d=256, n_layer=6, n_head=4, seq=256)
    torch.manual_seed(0)
    model = lab.GPT(mc).to(device)
    cfg = lab.RunCfg(name=name, method="baseline", seed=0, flops=flops_budget, lr=lr, model=asdict(mc))
    opts = lab.make_opts(model, cfg)
    loader = lab.Loader(train_t, seed=0, device=device)

    fpt = lab.flops_fwd_per_token(mc, mc.seq)
    bsz = cfg.batch_tokens // mc.seq
    step_flops = 3.0 * fpt * bsz * mc.seq

    used = 0.0
    tokens_trained = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    tr0 = time.time()
    while used < flops_budget:
        frac = used / flops_budget
        lm = lab.lr_at(frac, cfg)
        for o in opts:
            for g in o.param_groups:
                g.setdefault("base_lr", g["lr"])
                g["lr"] = g["base_lr"] * lm
        xb = loader.batch(bsz, mc.seq)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(xb[:, :-1], xb[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        used += step_flops
        tokens_trained += bsz * mc.seq
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.time() - tr0

    clean_bpb, val_toks = eval_true_bpb(model, tok, val_clean, mc.seq, device)
    probe_bpb = {}
    for pname, pbytes in val_probes.items():
        pb, _ = eval_true_bpb(model, tok, pbytes, mc.seq, device)
        probe_bpb[pname] = pb

    # Measure inference throughput (decoded bytes / sec at batch=32, seq=256)
    model.eval()
    dummy = torch.randint(0, mc.vocab, (32, mc.seq), device=device)
    with torch.no_grad():
        for _ in range(5):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ti = time.time()
        for _ in range(30):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_inf = time.time() - ti
    toks_per_sec = (30 * 32 * mc.seq) / dt_inf
    bytes_per_sec = toks_per_sec * compression

    res = {
        "name": name,
        "vocab": len(tok.vocab),
        "params_nonemb": model.n_params_nonemb(),
        "params_total": sum(p.numel() for p in model.parameters()),
        "encode_seconds": enc_s,
        "train_seconds": train_s,
        "train_tokens_pool": len(train_ids),
        "tokens_trained": tokens_trained,
        "epochs_approx": tokens_trained / len(train_ids),
        "bytes_per_token": compression,
        "clean_bpb": clean_bpb,
        "probes_bpb": probe_bpb,
        "infer_tokens_per_s": toks_per_sec,
        "infer_bytes_per_s": bytes_per_sec,
    }
    print(
        f"[{name}] b/tok={compression:.3f} | clean={clean_bpb:.4f} bpb | "
        f"double_sp={probe_bpb['double_space']:.4f} | typo={probe_bpb['typo_swap']:.4f} | "
        f"upper={probe_bpb['upper_20']:.4f} | inf={bytes_per_sec/1e6:.2f} MB/s",
        flush=True,
    )
    return res, model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(DATA_DIR, "tinystories_train300m.txt"), "rb") as f:
        tok_train_bytes = f.read(150_000)
        f.seek(20_000_000)
        main_train_bytes = f.read(12_000_000)
    with open(os.path.join(DATA_DIR, "tinystories_valid.txt"), "rb") as f:
        val_clean = f.read(512_000)

    std_tok, sup_tok = train_tokenizers(tok_train_bytes, total_merges=768, split_at=384)

    # Lossless round-trip check
    sample = val_clean[:10_000]
    assert std_tok.decode(std_tok.encode(sample)) == sample, "std_tok round-trip failed"
    assert sup_tok.decode(sup_tok.encode(sample)) == sample, "sup_tok round-trip failed"

    tuned_p = os.path.join(RESULTS, "tuned_lrs.json")
    lr = 3e-3
    if os.path.exists(tuned_p):
        with open(tuned_p, "r", encoding="utf-8") as fh:
            lr = json.load(fh).get("best_adam_lr", 3e-3)

    probe_slice = val_clean[:256_000]
    val_probes = {
        "double_space": perturb_double_space(probe_slice, seed=42),
        "typo_swap": perturb_typo_swap(probe_slice, seed=42),
        "upper_20": perturb_upper_lines(probe_slice, seed=42),
    }

    flops_budget = 1.2e14
    r_std, m_std = train_and_eval_tok("std_bpe", std_tok, main_train_bytes, val_clean, val_probes, lr, flops_budget, device)
    r_sup, m_sup = train_and_eval_tok("super_bpe", sup_tok, main_train_bytes, val_clean, val_probes, lr, flops_budget, device)

    sd1, sd2 = m_std.state_dict(), m_sup.state_dict()
    state_dict_match = (
        list(sd1.keys()) == list(sd2.keys())
        and all(sd1[k].shape == sd2[k].shape for k in sd1.keys())
        and r_std["params_nonemb"] == r_sup["params_nonemb"]
    )
    assert state_dict_match, "std_bpe and super_bpe model shapes differ!"

    summary = {
        "flops_budget": flops_budget,
        "lr": lr,
        "state_dict_match": state_dict_match,
        "token_savings_pct": 100.0 * (1.0 - r_std["bytes_per_token"] / r_sup["bytes_per_token"]),
        "infer_bytes_speedup": r_sup["infer_bytes_per_s"] / r_std["infer_bytes_per_s"],
        "std_bpe": r_std,
        "super_bpe": r_sup,
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "bpe_vs_superbpe.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved bpe_vs_superbpe.json | token savings={summary['token_savings_pct']:.1f}% | "
          f"inf speedup={summary['infer_bytes_speedup']:.2f}x | match={state_dict_match}", flush=True)


if __name__ == "__main__":
    main()
