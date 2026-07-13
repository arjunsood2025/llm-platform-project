"""Tokenize a document stream into fixed-size binary shards.

Layout: `<out_dir>/shard_00000.bin`, ... plus `meta.json`. Each shard is a flat
array of token ids (uint16 when vocab fits, else uint32). Documents are
separated by `<|endoftext|>` so the model learns document boundaries and the
sampler can treat the corpus as one contiguous token stream (GPT-2 style).

    python -m data.pipeline.shard_writer --tokenizer tokenizer/tok32k.json \
        --input "data/raw/*.jsonl" --out data/shards/fineweb --shard-tokens 50000000
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from tokenizer.bpe import BPETokenizer, iter_text_files


class ShardWriter:
    def __init__(self, out_dir: str | Path, vocab_size: int, shard_tokens: int = 50_000_000):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.dtype = np.uint16 if vocab_size <= np.iinfo(np.uint16).max + 1 else np.uint32
        self.shard_tokens = shard_tokens
        self.buf = np.empty(shard_tokens, dtype=self.dtype)
        self.fill = 0
        self.shards: list[dict] = []
        self.total_tokens = 0
        self.total_docs = 0

    def add_document(self, ids: list[int]) -> None:
        self.total_docs += 1
        self.total_tokens += len(ids)
        arr = np.asarray(ids, dtype=self.dtype)
        while len(arr):
            take = min(len(arr), self.shard_tokens - self.fill)
            self.buf[self.fill : self.fill + take] = arr[:take]
            self.fill += take
            arr = arr[take:]
            if self.fill == self.shard_tokens:
                self._flush()

    def _flush(self) -> None:
        if self.fill == 0:
            return
        name = f"shard_{len(self.shards):05d}.bin"
        self.buf[: self.fill].tofile(self.out_dir / name)
        self.shards.append({"file": name, "tokens": int(self.fill)})
        self.fill = 0

    def finalize(self, tokenizer_path: str | None = None) -> dict:
        self._flush()
        meta = {
            "dtype": np.dtype(self.dtype).name,
            "shards": self.shards,
            "total_tokens": self.total_tokens,
            "total_docs": self.total_docs,
            "tokenizer": tokenizer_path,
        }
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta


def write_corpus(
    texts: Iterable[str],
    tokenizer: BPETokenizer,
    out_dir: str | Path,
    shard_tokens: int = 50_000_000,
    tokenizer_path: str | None = None,
) -> dict:
    w = ShardWriter(out_dir, tokenizer.vocab_size, shard_tokens)
    eot = tokenizer.eot_id
    for text in texts:
        w.add_document(tokenizer.encode_ordinary(text) + [eot])
    return w.finalize(tokenizer_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--input", nargs="+", help="txt/jsonl files or globs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-tokens", type=int, default=50_000_000)
    args = ap.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    files = [f for pattern in args.input for f in sorted(glob.glob(pattern))]
    meta = write_corpus(iter_text_files(files), tok, args.out, args.shard_tokens, args.tokenizer)
    print(f"wrote {meta['total_tokens']:,} tokens / {meta['total_docs']:,} docs "
          f"into {len(meta['shards'])} shards at {args.out}")


if __name__ == "__main__":
    main()
