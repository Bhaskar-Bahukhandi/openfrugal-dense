"""
Data streaming, open quality curation, and Rust BPE/SuperBPE tokenization
for OpenFrugal-Dense v1.

All raw validation splits (val_web, val_edu, val_wiki, val_code, val_stories)
and downstream evals (ARC-Easy, HellaSwag, LAMBADA) are strictly disjoint from
training corpora, classifier seeds, and tokenizer training data.

Usage:
  python -m openfrugal.data
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from collections import OrderedDict

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(ROOT, "data", "openfrugal")
RAW_DIR = os.path.join(DATA_DIR, "raw")
MIX_DIR = os.path.join(DATA_DIR, "mixes")
TOK_DIR = os.path.join(DATA_DIR, "tokenizers")
SHARD_DIR = os.path.join(DATA_DIR, "shards")
EVAL_DIR = os.path.join(DATA_DIR, "evals")

EOT = "<|endoftext|>"
EOT_SEP = "\n<|endoftext|>\n"
VOCAB_SIZE = 16384
PUA_BASE = 0xF0000


# ----------------------------------------------------------------------------- HTTP range parquet reader
class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP file with persistent HTTPS keep-alive and large block caching."""

    def __init__(self, url: str, block_size: int = 4 * 1024 * 1024, max_blocks: int = 8):
        super().__init__()
        self.url = url
        self.block_size = block_size
        self.max_blocks = max_blocks
        self._pos = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self.resolved_url, self.size = self._probe(url)
        self._conn = None
        self._parsed = urllib.parse.urlsplit(self.resolved_url)

    def _get_conn(self) -> http.client.HTTPSConnection:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(
                self._parsed.hostname, self._parsed.port or 443, timeout=60
            )
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        self._reset_conn()
        super().close()

    @staticmethod
    def _probe(url: str) -> tuple[str, int]:
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "OpenFrugal/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    resolved = resp.geturl()
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        size = int(cr.split("/")[-1])
                    else:
                        size = int(resp.headers["Content-Length"])
                    return resolved, size
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("Unreachable")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self._pos = max(0, self._pos + offset)
        elif whence == io.SEEK_END:
            self._pos = max(0, self.size + offset)
        return self._pos

    def _fetch_block(self, blk_idx: int) -> bytes:
        cached = self._cache.get(blk_idx)
        if cached is not None:
            self._cache.move_to_end(blk_idx)
            return cached
        start = blk_idx * self.block_size
        end = min(self.size - 1, start + self.block_size - 1)
        if start > end:
            return b""
        path = self._parsed.path + (("?" + self._parsed.query) if self._parsed.query else "")
        for attempt in range(5):
            try:
                if self._parsed.scheme == "https":
                    conn = self._get_conn()
                    conn.request(
                        "GET",
                        path,
                        headers={"Range": f"bytes={start}-{end}", "User-Agent": "OpenFrugal/1.0"},
                    )
                    resp = conn.getresponse()
                    data = resp.read()
                    if resp.status in (200, 206):
                        self._cache[blk_idx] = data
                        if len(self._cache) > self.max_blocks:
                            self._cache.popitem(last=False)
                        return data
                    self._reset_conn()
                    if resp.status in (301, 302, 303, 307, 308, 403, 410):
                        self.resolved_url, _ = self._probe(self.url)
                        self._parsed = urllib.parse.urlsplit(self.resolved_url)
                        path = self._parsed.path + (("?" + self._parsed.query) if self._parsed.query else "")
                req = urllib.request.Request(
                    self.resolved_url,
                    headers={"Range": f"bytes={start}-{end}", "User-Agent": "OpenFrugal/1.0"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                self._cache[blk_idx] = data
                if len(self._cache) > self.max_blocks:
                    self._cache.popitem(last=False)
                return data
            except Exception:
                self._reset_conn()
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""

    def read(self, n: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self._pos
        n = min(n, self.size - self._pos)
        if n == 0:
            return b""
        out = bytearray()
        rem = n
        while rem > 0:
            blk = self._pos // self.block_size
            off = self._pos % self.block_size
            data = self._fetch_block(blk)
            take = min(rem, len(data) - off)
            if take <= 0:
                break
            out.extend(data[off:off + take])
            self._pos += take
            rem -= take
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def hf_parquet_urls(dataset: str, config: str, split: str) -> list[str]:
    api = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}&config={config}&split={split}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(api, headers={"User-Agent": "OpenFrugal/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            files = [f["url"] for f in d["parquet_files"] if f.get("split") == split]
            return files or [f["url"] for f in d["parquet_files"]]
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def clean_utf8_doc(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8").replace(EOT, "<|eot|>").strip()


def stream_parquet_docs(urls: list[str], target_bytes: int, text_candidates: tuple[str, ...],
                        score_candidates: tuple[str, ...] = ()) -> list[tuple[str, float]]:
    """Stream (doc_text, score) pairs from remote parquet row groups until >= target_bytes."""
    docs: list[tuple[str, float]] = []
    tot_bytes = 0
    for url in urls:
        f = HTTPRangeFile(url)
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        tcol = next((c for c in text_candidates if c in names), None)
        if tcol is None:
            raise KeyError(f"None of {text_candidates} in {names}")
        scol = next((c for c in score_candidates if c in names), None)
        cols = [tcol] + ([scol] if scol else [])
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            texts = tbl.column(tcol).to_pylist()
            scores = tbl.column(scol).to_pylist() if scol else [0.0] * len(texts)
            for txt, sc in zip(texts, scores):
                if not txt:
                    continue
                c = clean_utf8_doc(str(txt))
                if not c:
                    continue
                b = len(c.encode("utf-8")) + len(EOT_SEP)
                docs.append((c, float(sc) if sc is not None else 0.0))
                tot_bytes += b
                if tot_bytes >= target_bytes:
                    return docs
    return docs


def write_docs(path: str, docs: list[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(EOT_SEP.join(docs) + "\n")


def read_docs(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    return [d.strip() for d in raw.split(EOT_SEP) if d.strip()]


# ----------------------------------------------------------------------------- Step 1: stream raw corpora + evals
def prepare_raw_datasets():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    fw_seed = os.path.join(RAW_DIR, "raw_web_seed.txt")
    fw_train = os.path.join(RAW_DIR, "raw_web_train.txt")
    fw_val = os.path.join(RAW_DIR, "val_web.txt")

    if not (os.path.exists(fw_seed) and os.path.exists(fw_train) and os.path.exists(fw_val)):
        print("Streaming HuggingFaceFW/fineweb (~218 MB)...", flush=True)
        urls = hf_parquet_urls("HuggingFaceFW/fineweb", "sample-10BT", "train")
        docs_scores = stream_parquet_docs(urls, 218_000_000, ("text",))
        seed_docs, train_docs, val_docs = [], [], []
        acc = 0
        for d, _ in docs_scores:
            blen = len(d.encode("utf-8")) + len(EOT_SEP)
            if acc < 10_000_000:
                seed_docs.append(d)
            elif acc < 215_000_000:
                train_docs.append(d)
            else:
                val_docs.append(d)
            acc += blen
        write_docs(fw_seed, seed_docs)
        write_docs(fw_train, train_docs)
        write_docs(fw_val, val_docs)
        print(f"  fineweb split: seed={len(seed_docs)} docs, train={len(train_docs)} docs, val={len(val_docs)} docs", flush=True)

    ed_seed = os.path.join(RAW_DIR, "edu_seed.txt")
    ed_train = os.path.join(RAW_DIR, "edu_train.txt")
    ed_high = os.path.join(RAW_DIR, "edu_high_train.txt")
    ed_val = os.path.join(RAW_DIR, "val_edu.txt")
    if not (os.path.exists(ed_seed) and os.path.exists(ed_train) and os.path.exists(ed_high) and os.path.exists(ed_val)):
        print("Streaming HuggingFaceFW/fineweb-edu (~118 MB)...", flush=True)
        urls = hf_parquet_urls("HuggingFaceFW/fineweb-edu", "sample-10BT", "train")
        docs_scores = stream_parquet_docs(urls, 118_000_000, ("text",), ("score", "int_score"))
        seed_docs, train_pairs, val_docs = [], [], []
        acc = 0
        for d, sc in docs_scores:
            blen = len(d.encode("utf-8")) + len(EOT_SEP)
            if acc < 10_000_000:
                seed_docs.append(d)
            elif acc < 115_000_000:
                train_pairs.append((d, sc))
            else:
                val_docs.append(d)
            acc += blen
        high_docs = [d for d, sc in train_pairs if sc >= 3.5]
        if len(high_docs) < 0.25 * len(train_pairs):
            sorted_tp = sorted(train_pairs, key=lambda x: x[1], reverse=True)
            high_docs = [d for d, _ in sorted_tp[: max(1, int(0.35 * len(sorted_tp)))]]
        write_docs(ed_seed, seed_docs)
        write_docs(ed_train, [d for d, _ in train_pairs])
        write_docs(ed_high, high_docs)
        write_docs(ed_val, val_docs)
        print(f"  fineweb-edu split: seed={len(seed_docs)}, train={len(train_pairs)}, high={len(high_docs)}, val={len(val_docs)}", flush=True)

    val_wiki = os.path.join(RAW_DIR, "val_wiki.txt")
    if not os.path.exists(val_wiki):
        print("Streaming Salesforce/wikitext validation+test (~1.5-2.5 MB)...", flush=True)
        u_val = hf_parquet_urls("Salesforce/wikitext", "wikitext-103-raw-v1", "validation")
        u_tst = hf_parquet_urls("Salesforce/wikitext", "wikitext-103-raw-v1", "test")
        wdocs = stream_parquet_docs(u_val + u_tst, 2_500_000, ("text",))
        lines = [d for d, _ in wdocs if len(d) >= 40]
        with open(val_wiki, "w", encoding="utf-8") as fh:
            fh.write("\n\n".join(lines) + "\n")

    val_code = os.path.join(RAW_DIR, "val_code.txt")
    if not os.path.exists(val_code):
        print("Streaming codeparrot/codeparrot-clean-valid (~2.5 MB)...", flush=True)
        u_code = hf_parquet_urls("codeparrot/codeparrot-clean-valid", "default", "train")
        cdocs = stream_parquet_docs(u_code, 2_500_000, ("content", "code", "text"))
        write_docs(val_code, [d for d, _ in cdocs])

    val_stories = os.path.join(RAW_DIR, "val_stories.txt")
    if not os.path.exists(val_stories):
        src = os.path.join(ROOT, "data", "tinystories_valid.txt")
        with open(src, "rb") as f:
            chunk = f.read(2_550_000).decode("utf-8", errors="replace")
        cut = chunk.rfind("<|endoftext|>")
        if cut > 1_000_000:
            chunk = chunk[:cut]
        with open(val_stories, "w", encoding="utf-8") as fh:
            fh.write(chunk)

    # Downstream zero-shot benchmarks (500 items each)
    arc_p = os.path.join(EVAL_DIR, "eval_arc_easy.json")
    if not os.path.exists(arc_p):
        print("Fetching ARC-Easy (500 items)...", flush=True)
        url = hf_parquet_urls("allenai/ai2_arc", "ARC-Easy", "test")[0]
        tbl = pq.ParquetFile(HTTPRangeFile(url)).read()
        items = []
        for q, ch, ak in zip(tbl["question"].to_pylist(), tbl["choices"].to_pylist(), tbl["answerKey"].to_pylist()):
            texts = ch["text"]
            labels = ch["label"]
            if len(texts) == 4 and ak in labels:
                items.append({"question": q, "choices": texts, "answer_idx": labels.index(ak)})
            if len(items) == 500:
                break
        with open(arc_p, "w", encoding="utf-8") as fh:
            json.dump(items, fh)

    hs_p = os.path.join(EVAL_DIR, "eval_hellaswag.json")
    if not os.path.exists(hs_p):
        print("Fetching HellaSwag validation (500 items)...", flush=True)
        url = hf_parquet_urls("Rowan/hellaswag", "default", "validation")[0]
        pf = pq.ParquetFile(HTTPRangeFile(url))
        items = []
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["ctx", "endings", "label"])
            for ctx, ends, lab in zip(tbl["ctx"].to_pylist(), tbl["endings"].to_pylist(), tbl["label"].to_pylist()):
                if len(ends) == 4 and str(lab).isdigit():
                    items.append({"ctx": ctx, "endings": ends, "label": int(lab)})
                if len(items) == 500:
                    break
            if len(items) == 500:
                break
        with open(hs_p, "w", encoding="utf-8") as fh:
            json.dump(items, fh)

    lam_p = os.path.join(EVAL_DIR, "eval_lambada.json")
    if not os.path.exists(lam_p):
        print("Fetching LAMBADA OpenAI (500 items)...", flush=True)
        url = hf_parquet_urls("EleutherAI/lambada_openai", "en", "test")[0]
        tbl = pq.ParquetFile(HTTPRangeFile(url)).read()
        items = []
        for txt in tbl["text"].to_pylist():
            m = re.match(r"^(.*?)(\s+\S+)\s*$", txt, flags=re.DOTALL)
            if m and m.group(1).strip():
                items.append({"prefix": m.group(1), "target": m.group(2)})
            if len(items) == 500:
                break
        with open(lam_p, "w", encoding="utf-8") as fh:
            json.dump(items, fh)


# ----------------------------------------------------------------------------- Step 2: open curation + 4 mixes
def _normalize_for_curation(doc: str) -> str:
    lines = [ln.rstrip() for ln in doc.splitlines()]
    text = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def _passes_hygiene(doc: str) -> bool:
    if len(doc) < 120:
        return False
    alnum = sum(c.isalnum() for c in doc)
    return (alnum / len(doc)) >= 0.50


def curate_and_mix() -> dict:
    os.makedirs(MIX_DIR, exist_ok=True)
    stats_path = os.path.join(DATA_DIR, "curation_stats.json")
    mix_files = ["raw_web.txt", "self_curated_web.txt", "edu_mix.txt", "anneal_mix.txt"]
    if os.path.exists(stats_path) and all(os.path.exists(os.path.join(MIX_DIR, f)) for f in mix_files):
        with open(stats_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    t0 = time.time()
    raw_seed = read_docs(os.path.join(RAW_DIR, "raw_web_seed.txt"))
    edu_seed = read_docs(os.path.join(RAW_DIR, "edu_seed.txt"))

    X_seed = raw_seed + edu_seed
    y_seed = np.array([0] * len(raw_seed) + [1] * len(edu_seed), dtype=np.int64)
    X_tr, X_va, y_tr, y_va = train_test_split(X_seed, y_seed, test_size=0.20, stratify=y_seed, random_state=42)

    tf0 = time.time()
    vec = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tr_v = vec.fit_transform(X_tr)
    clf = LogisticRegression(max_iter=200, C=1.0)
    clf.fit(X_tr_v, y_tr)
    val_auc = float(roc_auc_score(y_va, clf.predict_proba(vec.transform(X_va))[:, 1]))
    # Refit on 100% of seed
    X_all_v = vec.fit_transform(X_seed)
    clf.fit(X_all_v, y_seed)
    fit_seconds = time.time() - tf0

    # Hygiene + SHA-1 exact dedup on raw_web_train
    raw_docs = read_docs(os.path.join(RAW_DIR, "raw_web_train.txt"))
    seen_hashes: set[str] = set()
    hygiene_kept = 0
    dedup_docs: list[str] = []
    for d in raw_docs:
        nd = _normalize_for_curation(d)
        if not _passes_hygiene(nd):
            continue
        hygiene_kept += 1
        h = hashlib.sha1(nd.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            dedup_docs.append(nd)

    ts0 = time.time()
    scores = np.empty(len(dedup_docs), dtype=np.float32)
    bs = 10_000
    for i in range(0, len(dedup_docs), bs):
        scores[i:i + bs] = clf.predict_proba(vec.transform(dedup_docs[i:i + bs]))[:, 1]
    score_seconds = time.time() - ts0

    order = np.argsort(-scores)
    n_top30 = max(1, int(0.30 * len(order)))
    n_top10 = max(1, int(0.10 * len(order)))
    top30_docs = [dedup_docs[i] for i in order[:n_top30]]
    top10_docs = [dedup_docs[i] for i in order[:n_top10]]

    rng = random.Random(42)

    def _sample_bytes(pool: list[str], target_b: int) -> list[str]:
        idx = list(range(len(pool)))
        out: list[str] = []
        acc = 0
        while acc < target_b:
            rng.shuffle(idx)
            for i in idx:
                d = pool[i]
                out.append(d)
                acc += len(d.encode("utf-8")) + len(EOT_SEP)
                if acc >= target_b:
                    break
        return out

    def _interleave(a: list[str], b: list[str]) -> list[str]:
        comb = a + b
        rng.shuffle(comb)
        return comb

    # 1. raw_web (exact unfiltered 2023 baseline)
    write_docs(os.path.join(MIX_DIR, "raw_web.txt"), raw_docs)

    # 2. self_curated_web: 80% top-30% self-scored deduped FineWeb + 20% unfiltered FineWeb floor (~80 MB)
    top30_bytes = sum(len(d.encode("utf-8")) + len(EOT_SEP) for d in top30_docs)
    floor_for_self = _sample_bytes(raw_docs, int(0.25 * top30_bytes))  # 20% of total (0.25 / 1.25)
    self_docs = _interleave(top30_docs, floor_for_self)
    write_docs(os.path.join(MIX_DIR, "self_curated_web.txt"), self_docs)

    # 3. edu_mix: 75% edu_train + 25% unfiltered raw_web floor
    edu_docs = read_docs(os.path.join(RAW_DIR, "edu_train.txt"))
    edu_bytes = sum(len(d.encode("utf-8")) + len(EOT_SEP) for d in edu_docs)
    floor_for_edu = _sample_bytes(raw_docs, int(edu_bytes / 3.0))  # 25% of total
    write_docs(os.path.join(MIX_DIR, "edu_mix.txt"), _interleave(edu_docs, floor_for_edu))

    # 4. anneal_mix: 85% edu_high_train + 15% top-10% self_curated_web
    edu_high = read_docs(os.path.join(RAW_DIR, "edu_high_train.txt"))
    eh_bytes = sum(len(d.encode("utf-8")) + len(EOT_SEP) for d in edu_high)
    web_for_anneal = _sample_bytes(top10_docs, int(eh_bytes * (15.0 / 85.0)))
    write_docs(os.path.join(MIX_DIR, "anneal_mix.txt"), _interleave(edu_high, web_for_anneal))

    stats = {
        "seed_raw_docs": len(raw_seed),
        "seed_edu_docs": len(edu_seed),
        "classifier_val_roc_auc": val_auc,
        "classifier_fit_seconds": fit_seconds,
        "raw_web_train_docs": len(raw_docs),
        "hygiene_kept_docs": hygiene_kept,
        "dedup_kept_docs": len(dedup_docs),
        "score_seconds": score_seconds,
        "docs_per_sec": len(dedup_docs) / max(1e-6, score_seconds),
        "top30_docs": len(top30_docs),
        "top30_mb": top30_bytes / 1e6,
        "total_curation_seconds": time.time() - t0,
    }
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print(f"Curation stats: ROC-AUC={val_auc:.4f}, dedup={len(dedup_docs)}/{len(raw_docs)}, "
          f"score={stats['docs_per_sec']:.0f} docs/s, total={stats['total_curation_seconds']:.1f}s", flush=True)
    return stats


# ----------------------------------------------------------------------------- Step 3: Rust Tokenizers (V = 16,384)
def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


UNICODE_TO_BYTE = {v: k for k, v in _bytes_to_unicode().items()}


class StdBPEWrapper:
    def __init__(self, tok_path: str):
        self.tok = Tokenizer.from_file(tok_path)
        self.vocab_size = self.tok.get_vocab_size()
        assert self.vocab_size == VOCAB_SIZE
        self.id_to_bytes: list[bytes] = [b""] * self.vocab_size
        for i in range(self.vocab_size):
            s = self.tok.id_to_token(i)
            self.id_to_bytes[i] = bytes(UNICODE_TO_BYTE[c] for c in s)
        self.token_byte_lengths = np.array([len(b) for b in self.id_to_bytes], dtype=np.int32)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> bytes:
        return b"".join(self.id_to_bytes[i] for i in ids)


class SuperBPEWrapper:
    def __init__(self, p1_path: str, p2_path: str):
        self.p1 = Tokenizer.from_file(p1_path)
        self.p2 = Tokenizer.from_file(p2_path)
        self.vocab_size = self.p2.get_vocab_size()
        assert self.vocab_size == VOCAB_SIZE
        p1_v = self.p1.get_vocab_size()
        p1_bytes: list[bytes] = [b""] * p1_v
        for i in range(p1_v):
            s = self.p1.id_to_token(i)
            p1_bytes[i] = bytes(UNICODE_TO_BYTE[c] for c in s)

        self.id_to_bytes: list[bytes] = [b""] * self.vocab_size
        for i in range(self.vocab_size):
            pua_s = self.p2.id_to_token(i)
            self.id_to_bytes[i] = b"".join(p1_bytes[ord(ch) - PUA_BASE] for ch in pua_s)
        self.token_byte_lengths = np.array([len(b) for b in self.id_to_bytes], dtype=np.int32)

    def encode(self, text: str) -> list[int]:
        # Split on newline so superwords never span across document/line boundaries unnecessarily while crossing spaces freely
        out: list[int] = []
        # Fast batch encode per ~1 MB chunk of lines
        lines = text.splitlines(keepends=True)
        for i in range(0, len(lines), 4096):
            batch = lines[i:i + 4096]
            encs1 = self.p1.encode_batch(batch)
            pua_batch = ["".join(chr(PUA_BASE + tid) for tid in e.ids) for e in encs1]
            encs2 = self.p2.encode_batch(pua_batch)
            for e2 in encs2:
                out.extend(e2.ids)
        return out

    def decode(self, ids: list[int]) -> bytes:
        return b"".join(self.id_to_bytes[i] for i in ids)


def load_tokenizer(name: str):
    if name == "std_bpe_16k":
        return StdBPEWrapper(os.path.join(TOK_DIR, "std_bpe_16k.json"))
    if name == "super_bpe_16k":
        return SuperBPEWrapper(os.path.join(TOK_DIR, "super_p1_12k.json"), os.path.join(TOK_DIR, "super_p2_16k.json"))
    raise ValueError(f"Unknown tokenizer: {name}")


def _train_byte_level_bpe(lines: list[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            behavior="isolated",
        ),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[],
    )
    tok.train_from_iterator(lines, trainer=trainer)
    return tok


def train_tokenizers_16k():
    os.makedirs(TOK_DIR, exist_ok=True)
    std_p = os.path.join(TOK_DIR, "std_bpe_16k.json")
    p1_p = os.path.join(TOK_DIR, "super_p1_12k.json")
    p2_p = os.path.join(TOK_DIR, "super_p2_16k.json")

    if not (os.path.exists(std_p) and os.path.exists(p1_p) and os.path.exists(p2_p)):
        with open(os.path.join(RAW_DIR, "raw_web_train.txt"), "r", encoding="utf-8") as fh:
            sample = fh.read(25_000_000)
        lines = [ln for ln in sample.splitlines(keepends=True) if ln and ln != EOT + "\n"]

        t0 = time.time()
        std_tok = _train_byte_level_bpe(lines, VOCAB_SIZE)
        std_tok.save(std_p)
        print(f"Trained std_bpe_16k in {time.time() - t0:.1f}s", flush=True)

        t1 = time.time()
        p1_tok = _train_byte_level_bpe(lines, 12288)
        p1_tok.save(p1_p)

        # Phase II: encode into PUA alphabet and learn 4096 cross-space merges
        pua_lines: list[str] = []
        for i in range(0, len(lines), 4096):
            for enc in p1_tok.encode_batch(lines[i:i + 4096]):
                pua_lines.append("".join(chr(PUA_BASE + tid) for tid in enc.ids))

        p2_tok = Tokenizer(models.BPE())
        p2_tok.pre_tokenizer = None
        p2_trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            initial_alphabet=[chr(PUA_BASE + i) for i in range(12288)],
            max_token_length=16,
            special_tokens=[],
        )
        p2_tok.train_from_iterator(pua_lines, trainer=p2_trainer)
        p2_tok.save(p2_p)
        print(f"Trained super_bpe_16k (12288 -> 16384) in {time.time() - t1:.1f}s", flush=True)

    # Lossless round-trip check across all 5 validation domains
    std_w = load_tokenizer("std_bpe_16k")
    sup_w = load_tokenizer("super_bpe_16k")
    for vf in ("val_web.txt", "val_edu.txt", "val_wiki.txt", "val_code.txt", "val_stories.txt"):
        with open(os.path.join(RAW_DIR, vf), "r", encoding="utf-8") as fh:
            txt = fh.read(50_000)
        raw_b = txt.encode("utf-8")
        assert std_w.decode(std_w.encode(txt)) == raw_b, f"std_bpe round-trip failed on {vf}"
        assert sup_w.decode(sup_w.encode(txt)) == raw_b, f"super_bpe round-trip failed on {vf}"
    print("Verified 100% lossless round-trip for std_bpe_16k and super_bpe_16k across all 5 val domains.", flush=True)


# ----------------------------------------------------------------------------- Step 4: Pack uint16 binary shards
def pack_shards() -> dict:
    os.makedirs(SHARD_DIR, exist_ok=True)
    meta_path = os.path.join(DATA_DIR, "shard_stats.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    corpora = {
        "raw_web": os.path.join(MIX_DIR, "raw_web.txt"),
        "self_curated_web": os.path.join(MIX_DIR, "self_curated_web.txt"),
        "edu_mix": os.path.join(MIX_DIR, "edu_mix.txt"),
        "anneal_mix": os.path.join(MIX_DIR, "anneal_mix.txt"),
        "edu_seed": os.path.join(RAW_DIR, "edu_seed.txt"),
    }

    stats: dict = {}
    for tok_name in ("std_bpe_16k", "super_bpe_16k"):
        tok = load_tokenizer(tok_name)
        tdir = os.path.join(SHARD_DIR, tok_name)
        os.makedirs(tdir, exist_ok=True)
        stats[tok_name] = {}
        for cname, cpath in corpora.items():
            out_bin = os.path.join(tdir, f"{cname}.bin")
            t0 = time.time()
            # Stream in 8 MB UTF-8 chunks split at newlines to keep RAM tiny
            total_bytes = 0
            total_tokens = 0
            with open(cpath, "r", encoding="utf-8") as src, open(out_bin, "wb") as dst:
                buf: list[str] = []
                buf_len = 0
                for line in src:
                    buf.append(line)
                    buf_len += len(line)
                    if buf_len >= 4_000_000:
                        txt = "".join(buf)
                        total_bytes += len(txt.encode("utf-8"))
                        ids = tok.encode(txt)
                        arr = np.array(ids, dtype=np.uint16)
                        dst.write(arr.tobytes())
                        total_tokens += len(arr)
                        buf, buf_len = [], 0
                if buf:
                    txt = "".join(buf)
                    total_bytes += len(txt.encode("utf-8"))
                    ids = tok.encode(txt)
                    arr = np.array(ids, dtype=np.uint16)
                    dst.write(arr.tobytes())
                    total_tokens += len(arr)
            bpt = total_bytes / max(1, total_tokens)
            stats[tok_name][cname] = {
                "tokens": total_tokens,
                "bytes": total_bytes,
                "bytes_per_token": bpt,
                "encode_seconds": time.time() - t0,
            }
            print(f"[{tok_name}/{cname}] {total_tokens/1e6:.2f}M tokens | {bpt:.3f} B/tok | {stats[tok_name][cname]['encode_seconds']:.1f}s", flush=True)

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def _iter_parquet_batches(
    urls: list[str],
    text_candidates: tuple[str, ...],
    score_candidates: tuple[str, ...] = (),
    batch_docs: int = 1024,
):
    """Yield batches of (clean_doc, score) from remote parquet shards row-group by row-group."""
    for url in urls:
        f = HTTPRangeFile(url)
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        tcol = next((c for c in text_candidates if c in names), None)
        if tcol is None:
            raise KeyError(f"None of {text_candidates} in {names}")
        scol = next((c for c in score_candidates if c in names), None)
        cols = [tcol] + ([scol] if scol else [])
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            texts = tbl.column(tcol).to_pylist()
            scores = tbl.column(scol).to_pylist() if scol else [0.0] * len(texts)
            buf: list[tuple[str, float]] = []
            for txt, sc in zip(texts, scores):
                if not txt:
                    continue
                c = clean_utf8_doc(str(txt))
                if not c:
                    continue
                buf.append((c, float(sc) if sc is not None else 0.0))
                if len(buf) >= batch_docs:
                    yield buf
                    buf = []
            if buf:
                yield buf


def _encode_doc_batch(tok: StdBPEWrapper, docs: list[str]) -> np.ndarray:
    if not docs:
        return np.empty(0, dtype=np.uint16)
    encs = tok.tok.encode_batch([d + EOT_SEP for d in docs])
    total = sum(len(e.ids) for e in encs)
    out = np.empty(total, dtype=np.uint16)
    pos = 0
    for e in encs:
        n = len(e.ids)
        out[pos:pos + n] = e.ids
        pos += n
    return out


def prepare_chinchilla_200m_shards(force: bool = False) -> dict:
    """
    Stream >=210M fresh disjoint tokens directly from HuggingFaceFW/fineweb and
    fineweb-edu parquet shards [1:] (strictly disjoint from [0] used for val/seeds)
    and pack uint16 shards under std_bpe_16k for single-epoch Chinchilla 20D training.
    """
    tdir = os.path.join(SHARD_DIR, "std_bpe_16k")
    os.makedirs(tdir, exist_ok=True)
    raw_bin = os.path.join(tdir, "raw_web_200m.bin")
    edu_mix_bin = os.path.join(tdir, "edu_mix_200m.bin")
    anneal_bin = os.path.join(tdir, "anneal_mix_50m.bin")

    targets = {
        "raw_web_200m": (raw_bin, 210_000_000),
        "edu_mix_200m": (edu_mix_bin, 210_000_000),
        "anneal_mix_50m": (anneal_bin, 55_000_000),
    }
    if not force and all(
        os.path.exists(p) and (os.path.getsize(p) // 2) >= req for p, req in targets.values()
    ):
        stats = {k: int(os.path.getsize(p) // 2) for k, (p, _) in targets.items()}
        print(f"Chinchilla 200M shards cached: {stats}", flush=True)
        return stats

    tok = load_tokenizer("std_bpe_16k")
    fw_urls = hf_parquet_urls("HuggingFaceFW/fineweb", "sample-10BT", "train")[1:]
    ed_urls = hf_parquet_urls("HuggingFaceFW/fineweb-edu", "sample-10BT", "train")[1:]
    assert fw_urls and ed_urls, "Insufficient parquet shards in [1:] for disjoint Chinchilla streaming"

    fw_iter = _iter_parquet_batches(fw_urls, ("text",), batch_docs=1024)
    ed_iter = _iter_parquet_batches(ed_urls, ("text",), ("score", "int_score"), batch_docs=1024)

    def _next_report(val: int, step: int = 25_000_000) -> int:
        return ((val // step) + 1) * step

    # 1. raw_web_200m.bin (>= 210M fresh FineWeb tokens)
    if force or not (os.path.exists(raw_bin) and (os.path.getsize(raw_bin) // 2) >= 210_000_000):
        t0 = time.time()
        tmp = raw_bin + ".tmp"
        tok_cnt = 0
        nxt_rep = 25_000_000
        with open(tmp, "wb") as dst:
            for batch in fw_iter:
                arr = _encode_doc_batch(tok, [d for d, _ in batch])
                dst.write(arr.tobytes())
                tok_cnt += len(arr)
                if tok_cnt >= nxt_rep:
                    print(f"  [raw_web_200m] {tok_cnt/1e6:.2f}M tokens ({time.time()-t0:.1f}s)", flush=True)
                    nxt_rep = _next_report(tok_cnt)
                if tok_cnt >= 210_000_000:
                    break
        os.replace(tmp, raw_bin)
        print(f"[std_bpe_16k/raw_web_200m] {tok_cnt/1e6:.2f}M tokens in {time.time()-t0:.1f}s", flush=True)

    # 2. edu_mix_200m.bin (>= 210M fresh interleaved 60% Edu / 40% FineWeb tokens)
    #    While streaming ed_iter here, also tee any score >= 3.5 docs into anneal_mix_50m!
    anneal_tmp = anneal_bin + ".tmp"
    anneal_cnt = 0
    build_anneal = force or not (os.path.exists(anneal_bin) and (os.path.getsize(anneal_bin) // 2) >= 55_000_000)
    anneal_fh = open(anneal_tmp, "wb") if build_anneal else None

    if force or not (os.path.exists(edu_mix_bin) and (os.path.getsize(edu_mix_bin) // 2) >= 210_000_000):
        t0 = time.time()
        tmp = edu_mix_bin + ".tmp"
        edu_cnt = 0
        web_cnt = 0
        nxt_rep = 25_000_000
        with open(tmp, "wb") as dst:
            while (edu_cnt + web_cnt) < 210_000_000:
                tot = edu_cnt + web_cnt
                need_edu = (tot == 0) or (edu_cnt / float(tot) < 0.60)
                if need_edu:
                    try:
                        batch = next(ed_iter)
                    except StopIteration:
                        break
                    arr = _encode_doc_batch(tok, [d for d, _ in batch])
                    dst.write(arr.tobytes())
                    edu_cnt += len(arr)
                    if anneal_fh is not None and anneal_cnt < 55_000_000:
                        hi = [d for d, sc in batch if sc >= 3.5]
                        if hi:
                            a_arr = _encode_doc_batch(tok, hi)
                            anneal_fh.write(a_arr.tobytes())
                            anneal_cnt += len(a_arr)
                else:
                    try:
                        batch = next(fw_iter)
                    except StopIteration:
                        break
                    arr = _encode_doc_batch(tok, [d for d, _ in batch])
                    dst.write(arr.tobytes())
                    web_cnt += len(arr)
                tot_now = edu_cnt + web_cnt
                if tot_now >= nxt_rep:
                    frac_e = 100.0 * edu_cnt / max(1, tot_now)
                    print(
                        f"  [edu_mix_200m] {tot_now/1e6:.2f}M tokens ({frac_e:.1f}% edu, anneal={anneal_cnt/1e6:.2f}M, {time.time()-t0:.1f}s)",
                        flush=True,
                    )
                    nxt_rep = _next_report(tot_now)
        os.replace(tmp, edu_mix_bin)
        tot_now = edu_cnt + web_cnt
        print(
            f"[std_bpe_16k/edu_mix_200m] {tot_now/1e6:.2f}M tokens ({100.0*edu_cnt/max(1,tot_now):.1f}% edu) in {time.time()-t0:.1f}s",
            flush=True,
        )

    # 3. anneal_mix_50m.bin (>= 55M fresh high-score FineWeb-Edu tokens, score >= 3.5)
    if anneal_fh is not None:
        t0 = time.time()
        nxt_rep = _next_report(anneal_cnt, 15_000_000)
        try:
            if anneal_cnt < 55_000_000:
                for batch in ed_iter:
                    high_docs = [d for d, sc in batch if sc >= 3.5]
                    if not high_docs:
                        continue
                    arr = _encode_doc_batch(tok, high_docs)
                    anneal_fh.write(arr.tobytes())
                    anneal_cnt += len(arr)
                    if anneal_cnt >= nxt_rep:
                        print(f"  [anneal_mix_50m] {anneal_cnt/1e6:.2f}M tokens ({time.time()-t0:.1f}s)", flush=True)
                        nxt_rep = _next_report(anneal_cnt, 15_000_000)
                    if anneal_cnt >= 55_000_000:
                        break
        finally:
            anneal_fh.close()
        os.replace(anneal_tmp, anneal_bin)
        print(f"[std_bpe_16k/anneal_mix_50m] {anneal_cnt/1e6:.2f}M tokens in {time.time()-t0:.1f}s", flush=True)

    stats = {k: int(os.path.getsize(p) // 2) for k, (p, _) in targets.items()}
    for k, (_, req) in targets.items():
        assert stats[k] >= req, f"Shard {k} has {stats[k]} tokens < required {req}"
    print(f"Verified Chinchilla 200M shards: {stats}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chinchilla200m", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.chinchilla200m:
        prepare_chinchilla_200m_shards(force=args.force)
        return
    prepare_raw_datasets()
    curate_and_mix()
    train_tokenizers_16k()
    pack_shards()
    print("openfrugal.data pipeline complete.", flush=True)


if __name__ == "__main__":
    main()
