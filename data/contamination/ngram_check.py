"""Benchmark-contamination filter: flag training docs sharing long word
n-grams with eval sets (GPT-3 used 13-grams; we default to 8 since our eval
prompts are short).

Build the eval n-gram index once, then stream training docs against it.
A doc is contaminated if >= `min_hits` of its n-grams appear in any eval set.

    python -m data.contamination.ngram_check --train "data/raw/deduped.jsonl" \
        --eval-texts evals/eval_texts.jsonl --out data/raw/clean.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from typing import Iterable

_WORD = re.compile(r"[a-z0-9']+")


def _ngrams(text: str, n: int) -> set[str]:
    words = _WORD.findall(text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def build_eval_index(eval_texts: Iterable[str], n: int = 8) -> set[str]:
    index: set[str] = set()
    for t in eval_texts:
        index |= _ngrams(t, n)
    return index


def is_contaminated(doc: str, index: set[str], n: int = 8, min_hits: int = 1) -> bool:
    hits = 0
    words = _WORD.findall(doc.lower())
    for i in range(len(words) - n + 1):
        if " ".join(words[i : i + n]) in index:
            hits += 1
            if hits >= min_hits:
                return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", help="training jsonl files/globs")
    ap.add_argument("--eval-texts", nargs="+", help="jsonl of benchmark prompts/answers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--min-hits", type=int, default=1)
    args = ap.parse_args()

    eval_files = [f for p in args.eval_texts for f in sorted(glob.glob(p))]
    eval_texts = []
    for fp in eval_files:
        with open(fp, encoding="utf-8") as f:
            eval_texts.extend(json.loads(line)["text"] for line in f if line.strip())
    index = build_eval_index(eval_texts, args.n)
    print(f"eval index: {len(index):,} {args.n}-grams from {len(eval_texts):,} eval texts")

    train_files = [f for p in args.train for f in sorted(glob.glob(p))]
    kept = flagged = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for fp in train_files:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    doc = json.loads(line)["text"]
                    if is_contaminated(doc, index, args.n, args.min_hits):
                        flagged += 1
                    else:
                        out.write(line)
                        kept += 1
    print(f"kept {kept:,}, flagged {flagged:,} contaminated docs -> {args.out}")


if __name__ == "__main__":
    main()
