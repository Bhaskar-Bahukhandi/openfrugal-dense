"""
Unbiased Importance-Sampled Vocabulary Output Head for OpenFrugal-Dense v3 & v4
(3D Joint Growth: Width x Depth x Output Vocab Head).

Partitions V = H (top k_head frequent tokens) union T (remaining V - k_head tail tokens).
For each training batch with unique tail targets P subset T:
  - Keeps 100% of H and 100% of batch positives P
  - Samples k_neg uniform tail negatives N subset (T \\ P) without replacement
    using a pre-allocated ring buffer + bitmask (zero per-step torch.unique/full alloc)
  - Evaluates logits ONLY on u_ids = [H, P, N] of size V_eff << V
  - Adds exact Horvitz-Thompson partition correction log((|T| - |P|) / |N|) to N logits
    so E[Z_hat] == Z_full identically, then anneals back to exact full V in late stage.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def compute_freq_order(arr: np.ndarray, vocab_size: int, sample_tokens: int = 2_000_000) -> torch.Tensor:
    n = min(len(arr), sample_tokens)
    sl = np.asarray(arr[:n], dtype=np.int64)
    counts = np.bincount(sl, minlength=vocab_size)
    order = np.argsort(-counts, kind="mergesort")
    return torch.from_numpy(order.astype(np.int64))


def sampled_head_schedule(frac: float, mode: str) -> tuple[int, int]:
    """Return (k_head, k_neg) for active FLOP fraction, or (0, 0) for full-vocab softmax."""
    if not mode:
        return 0, 0
    if mode == "k1024_70":
        return (1024, 512) if frac < 0.70 else (0, 0)
    if mode == "k512_70":
        return (512, 512) if frac < 0.70 else (0, 0)
    if mode == "grad_70":
        if frac < 0.40:
            return 512, 512
        if frac < 0.70:
            return 1024, 512
        return 0, 0
    if mode == "grad_40":
        if frac < 0.20:
            return 512, 512
        if frac < 0.40:
            return 1024, 512
        return 0, 0
    if mode == "grad_35":
        if frac < 0.15:
            return 512, 512
        if frac < 0.35:
            return 1024, 512
        return 0, 0
    if mode == "grad_25":
        if frac < 0.12:
            return 512, 512
        if frac < 0.25:
            return 1024, 512
        return 0, 0
    if mode == "k1024_80":
        return (1024, 512) if frac < 0.80 else (0, 0)
    raise ValueError(f"Unknown v3_head_mode: {mode}")


class UnbiasedSampledHead:
    def __init__(self, freq_order: torch.Tensor, vocab_size: int, device: torch.device):
        self.vocab_size = int(vocab_size)
        self.device = device
        self.freq_order = freq_order.to(device=device, dtype=torch.long)
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._rings: dict[int, list] = {}
        self._pos_mask = torch.zeros(self.vocab_size, device=self.device, dtype=torch.bool)
        self._inv_map = torch.empty(self.vocab_size, device=self.device, dtype=torch.long)

    def _get_split(self, k_head: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._cache.get(k_head)
        if cached is not None:
            return cached
        head_ids = self.freq_order[:k_head]
        tail_ids = self.freq_order[k_head:]
        is_tail = torch.zeros(self.vocab_size, device=self.device, dtype=torch.bool)
        is_tail[tail_ids] = True
        self._cache[k_head] = (head_ids, tail_ids, is_tail)
        return head_ids, tail_ids, is_tail

    def sample_subset(
        self, targets: torch.Tensor, k_head: int, k_neg: int
    ) -> tuple[torch.Tensor, int, int, int, int]:
        """Return (u_ids, k_head, n_pos, n_tail, k_neg_eff)."""
        head_ids, tail_ids, is_tail = self._get_split(k_head)
        n_tail = int(tail_ids.numel())

        self._pos_mask.zero_()
        self._pos_mask.index_fill_(0, targets.reshape(-1), True)
        self._pos_mask.logical_and_(is_tail)
        pos_tail = self._pos_mask.nonzero(as_tuple=False).squeeze(-1)
        n_pos = int(pos_tail.numel())

        n_avail = n_tail - n_pos
        k_neg_eff = min(int(k_neg), max(0, n_avail))
        if k_neg_eff > 0:
            m = min(n_tail, int(k_neg_eff * 1.35) + 64)
            ring = self._rings.get(k_head)
            if ring is None:
                ring = [tail_ids[torch.randperm(n_tail, device=self.device)], 0]
                self._rings[k_head] = ring
            perm_tail, cur = ring
            if cur + m > n_tail:
                perm_tail = tail_ids[torch.randperm(n_tail, device=self.device)]
                cur = 0
            cand = perm_tail[cur:cur + m]
            ring[0] = perm_tail
            ring[1] = cur + m

            clean = cand[~self._pos_mask[cand]]
            if clean.numel() >= k_neg_eff:
                neg_ids = clean[:k_neg_eff]
            else:
                avail_mask = is_tail & (~self._pos_mask)
                avail_ids = avail_mask.nonzero(as_tuple=False).squeeze(-1)
                perm = torch.randperm(avail_ids.numel(), device=self.device)[:k_neg_eff]
                neg_ids = avail_ids[perm]
            u_ids = torch.cat([head_ids, pos_tail, neg_ids], dim=0)
        elif n_pos > 0:
            u_ids = torch.cat([head_ids, pos_tail], dim=0)
        else:
            u_ids = head_ids
        return u_ids, k_head, n_pos, n_tail, k_neg_eff

    def forward_loss(
        self,
        h_final: torch.Tensor,
        targets: torch.Tensor,
        emb_weight: torch.Tensor,
        k_head: int,
        k_neg: int,
    ) -> tuple[torch.Tensor, int]:
        u_ids, kh, n_pos, n_tail, k_neg_eff = self.sample_subset(targets, k_head, k_neg)
        v_eff = int(u_ids.numel())

        self._inv_map[u_ids] = torch.arange(v_eff, device=self.device, dtype=torch.long)
        mapped = self._inv_map[targets]

        lg = F.linear(h_final, emb_weight[u_ids]).float()
        if k_neg_eff > 0 and (n_tail - n_pos) > k_neg_eff:
            lg[..., kh + n_pos:] += math.log((n_tail - n_pos) / float(k_neg_eff))

        loss_tok = F.cross_entropy(
            lg.view(-1, v_eff), mapped.reshape(-1), reduction="none"
        ).view_as(targets)
        return loss_tok, v_eff
