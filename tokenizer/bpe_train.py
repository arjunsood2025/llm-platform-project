"""CLI: train the BPE tokenizer on local text/jsonl files or a HF dataset.

Examples:
    python -m tokenizer.bpe_train --input data/raw/*.txt --vocab-size 32768 \
        --output tokenizer/tok32k.json
    python -m tokenizer.bpe_train --hf-dataset roneneldan/TinyStories --hf-split train \
        --max-docs 200000 --vocab-size 8192 --output tokenizer/tok8k_tiny.json
"""
from __future__ import annotations

import argparse
import glob
import time
from itertools import islice

from tokenizer.bpe import BPETokenizer, iter_text_files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="*", default=[], help="text/jsonl files or globs")
    ap.add_argument("--hf-dataset", default=None, help="HF dataset name to stream instead of files")
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--hf-text-key", default="text")
    ap.add_argument("--max-docs", type=int, default=None, help="cap docs used for training")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    if args.hf_dataset:
        from datasets import load_dataset  # lazy: heavy import

        ds = load_dataset(args.hf_dataset, split=args.hf_split, streaming=True)
        texts = (row[args.hf_text_key] for row in ds)
    else:
        files = [f for pattern in args.input for f in sorted(glob.glob(pattern))]
        if not files:
            raise SystemExit("no input files matched; pass --input or --hf-dataset")
        texts = iter_text_files(files)

    if args.max_docs:
        texts = islice(texts, args.max_docs)

    tok = BPETokenizer()
    t0 = time.time()
    tok.train(texts, vocab_size=args.vocab_size, verbose=True)
    print(f"trained {tok.vocab_size}-token vocab in {time.time() - t0:.1f}s")
    tok.save(args.output)
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
