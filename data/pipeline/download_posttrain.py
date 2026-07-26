"""Download + convert post-training datasets to the shapes SFT/DPO expect.

Pretraining has `download.py`; the post-training stage needs two more sets that
`training.sft` / `training.dpo` read as local jsonl:

  * SFT  -> data/sft/ultrachat_mix.jsonl       {"messages": [{"role","content"}, ...]}
  * DPO  -> data/dpo/ultrafeedback_pairs.jsonl {"prompt": [...msgs...], "chosen": str, "rejected": str}

Both stream from the HuggingFace H4 datasets and cap with --max-docs so a small,
representative subset is enough for legitimate numbers on a 125M model.

    python -m data.pipeline.download_posttrain --task sft --max-docs 30000
    python -m data.pipeline.download_posttrain --task dpo --max-docs 4000
"""
from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

# (hf dataset, split) per task
SOURCES = {
    "sft": ("HuggingFaceH4/ultrachat_200k", "train_sft"),
    "dpo": ("HuggingFaceH4/ultrafeedback_binarized", "train_prefs"),
}


def _assistant_text(messages: list[dict]) -> str | None:
    """Last assistant turn's content from a message list, or None if absent."""
    for m in reversed(messages):
        if m.get("role") == "assistant" and m.get("content", "").strip():
            return m["content"]
    return None


def sft_rows(ds):
    for row in ds:
        msgs = row.get("messages") or []
        # keep only well-formed user/assistant turns with non-empty content
        clean = [
            {"role": m["role"], "content": m["content"]}
            for m in msgs
            if m.get("role") in ("user", "assistant") and m.get("content", "").strip()
        ]
        if len(clean) >= 2 and clean[0]["role"] == "user":
            yield {"messages": clean}


def dpo_rows(ds):
    for row in ds:
        prompt = (row.get("prompt") or "").strip()
        chosen = _assistant_text(row.get("chosen") or [])
        rejected = _assistant_text(row.get("rejected") or [])
        if prompt and chosen and rejected and chosen != rejected:
            yield {
                "prompt": [{"role": "user", "content": prompt}],
                "chosen": chosen,
                "rejected": rejected,
            }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=SOURCES, required=True)
    ap.add_argument("--out", default=None, help="output jsonl (default: the path SFT/DPO configs use)")
    ap.add_argument("--max-docs", type=int, default=None)
    args = ap.parse_args()

    from datasets import load_dataset  # lazy: heavy import

    name, split = SOURCES[args.task]
    ds = load_dataset(name, split=split, streaming=True)
    rows = (sft_rows if args.task == "sft" else dpo_rows)(ds)
    if args.max_docs:
        rows = islice(rows, args.max_docs)

    default_out = {
        "sft": "data/sft/ultrachat_mix.jsonl",
        "dpo": "data/dpo/ultrafeedback_pairs.jsonl",
    }[args.task]
    out = Path(args.out or default_out)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with out.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec) + "\n")
            n += 1
            if n % 5000 == 0:
                print(f"{n:,} records...")
    print(f"done: {n:,} records -> {out}")


if __name__ == "__main__":
    main()
