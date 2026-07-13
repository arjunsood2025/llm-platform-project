"""Download open corpora to local jsonl for the pipeline.

    python -m data.pipeline.download --corpus tinystories --out data/raw
    python -m data.pipeline.download --corpus fineweb-edu-10bt --out data/raw --max-docs 2000000

Everything streams — nothing is held in memory.
"""
from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

CORPORA = {
    # name: (hf dataset, config, split, text key)
    "tinystories": ("roneneldan/TinyStories", None, "train", "text"),
    "fineweb-edu-10bt": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
    "the-stack-py": ("bigcode/the-stack-smol", "data/python", "train", "content"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=CORPORA, required=True)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--docs-per-file", type=int, default=500_000)
    args = ap.parse_args()

    from datasets import load_dataset  # lazy: heavy import

    name, config, split, key = CORPORA[args.corpus]
    ds = load_dataset(name, config, split=split, streaming=True)
    rows = (r[key] for r in ds)
    if args.max_docs:
        rows = islice(rows, args.max_docs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n, file_idx, f = 0, 0, None
    for text in rows:
        if f is None or n % args.docs_per_file == 0:
            if f:
                f.close()
            f = (out / f"{args.corpus}_{file_idx:04d}.jsonl").open("w", encoding="utf-8")
            file_idx += 1
        f.write(json.dumps({"text": text}) + "\n")
        n += 1
        if n % 100_000 == 0:
            print(f"{n:,} docs...")
    if f:
        f.close()
    print(f"done: {n:,} docs -> {out}")


if __name__ == "__main__":
    main()
