"""MinHash + LSH near-duplicate detection over documents.

Pipeline: document -> word 5-gram shingles -> MinHash signature (n_perm hashes)
-> LSH banding (b bands of r rows; identical band => candidate pair) ->
union-find clusters -> keep the first document of each cluster.

With n_perm=128 and bands of r=8 rows, two docs with Jaccard similarity s
collide in at least one band with probability 1-(1-s^8)^16 — an S-curve with
threshold around s≈0.7, the standard web-dedup operating point.

    python -m data.dedup.minhash --input "data/raw/*.jsonl" --out data/raw/deduped.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import struct
from hashlib import blake2b
from pathlib import Path
from typing import Iterable

import numpy as np

_MERSENNE = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def _shingles(text: str, n: int = 5) -> set[bytes]:
    words = text.lower().split()
    if len(words) < n:
        return {" ".join(words).encode()} if words else set()
    return {" ".join(words[i : i + n]).encode() for i in range(len(words) - n + 1)}


def _hash64(data: bytes) -> int:
    return struct.unpack("<Q", blake2b(data, digest_size=8).digest())[0]


class MinHasher:
    """n_perm universal-hash permutations h_i(x) = (a_i * x + b_i) mod p.

    Coefficients and shingle hashes are kept < 2^32 so every a*x+b fits in
    uint64 without wraparound — numpy uint64 silently wraps mod 2^64, which
    would break the universal-hash guarantee if we allowed 61-bit operands.
    """

    def __init__(self, n_perm: int = 128, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _MAX_HASH, size=n_perm, dtype=np.uint64)
        self.b = rng.integers(0, _MAX_HASH, size=n_perm, dtype=np.uint64)
        self.n_perm = n_perm

    def signature(self, text: str) -> np.ndarray:
        sh = _shingles(text)
        if not sh:
            return np.zeros(self.n_perm, dtype=np.uint32)
        raw = np.fromiter((_hash64(s) & _MAX_HASH for s in sh), dtype=np.uint64, count=len(sh))
        # (n_perm, n_shingles) via broadcasting; all operands < 2^32 => no overflow
        vals = (raw[None, :] * self.a[:, None] + self.b[:, None]) % _MERSENNE
        return (vals.min(axis=1) & _MAX_HASH).astype(np.uint32)


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)  # smallest index becomes root


def dedup(texts: Iterable[str], n_perm: int = 128, bands: int = 16) -> tuple[list[int], int]:
    """Return (kept indices, number dropped). Keeps the earliest doc per cluster."""
    hasher = MinHasher(n_perm=n_perm)
    rows = n_perm // bands
    buckets: dict[tuple[int, bytes], int] = {}
    uf = UnionFind()
    n_docs = 0
    for i, text in enumerate(texts):
        n_docs += 1
        sig = hasher.signature(text)
        for band in range(bands):
            key = (band, sig[band * rows : (band + 1) * rows].tobytes())
            if key in buckets:
                uf.union(buckets[key], i)
            else:
                buckets[key] = i
    kept = [i for i in range(n_docs) if uf.find(i) == i]
    return kept, n_docs - len(kept)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=128)
    ap.add_argument("--bands", type=int, default=16)
    args = ap.parse_args()

    files = [f for p in args.input for f in sorted(glob.glob(p))]
    docs: list[str] = []
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            docs.extend(json.loads(line)["text"] for line in f if line.strip())

    kept, dropped = dedup(docs, args.n_perm, args.bands)
    with open(args.out, "w", encoding="utf-8") as f:
        for i in kept:
            f.write(json.dumps({"text": docs[i]}) + "\n")
    print(f"kept {len(kept):,} / {len(docs):,} docs ({dropped:,} near-duplicates removed)")


if __name__ == "__main__":
    main()
