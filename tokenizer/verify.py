"""Verify a trained tokenizer: round-trip correctness + compression ratio
versus tiktoken (GPT-4) and HF GPT-2, when those packages are installed.

    python -m tokenizer.verify --tokenizer tokenizer/tok32k.json --input data/raw/sample.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tokenizer.bpe import BPETokenizer


def compression(n_bytes: int, n_tokens: int) -> float:
    return n_bytes / max(n_tokens, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--input", required=True, help="text file to measure on")
    args = ap.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    text = Path(args.input).read_text(encoding="utf-8", errors="replace")
    n_bytes = len(text.encode("utf-8"))

    ids = tok.encode(text)
    assert tok.decode(ids) == text, "round-trip FAILED"
    print(f"round-trip: OK ({len(ids)} tokens)")
    print(f"ours      : {compression(n_bytes, len(ids)):.3f} bytes/token (vocab {tok.vocab_size})")

    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        n = len(enc.encode(text, disallowed_special=()))
        print(f"tiktoken  : {compression(n_bytes, n):.3f} bytes/token (vocab {enc.n_vocab})")
    except ImportError:
        print("tiktoken not installed — skipping")

    try:
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained("gpt2")
        n = len(hf.encode(text))
        print(f"gpt2 (HF) : {compression(n_bytes, n):.3f} bytes/token (vocab {hf.vocab_size})")
    except ImportError:
        print("transformers not installed — skipping")


if __name__ == "__main__":
    main()
