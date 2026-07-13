"""Supervised fine-tuning on chat data with loss masking and packing.

Input: jsonl where each line is {"messages": [{"role": ..., "content": ...}]}
(UltraChat/OpenHermes converted to this shape). Prompt tokens get label -100,
so the fused CE only trains on assistant responses.

    python -m training.sft --config training/configs/sft.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml

from model.config import PRESETS
from model.transformer import Transformer
from tokenizer.bpe import BPETokenizer
from training.checkpoint import load_checkpoint, save_checkpoint
from training.optim import build_optimizer, lr_at, set_lr
from training.templating import IGNORE, build_sft_example, pack_examples


def load_sft_batches(
    jsonl_path: str, tok: BPETokenizer, seq_len: int, batch_size: int, seed: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Tokenize, mask, pack, and batch the whole SFT set up front (SFT corpora
    are small enough to hold as tensors)."""
    examples = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(build_sft_example(tok, json.loads(line)["messages"]))
    packed = pack_examples(examples, seq_len + 1, tok.pad_id)  # +1 for shift
    ids = torch.tensor(packed.input_ids, dtype=torch.long)
    lab = torch.tensor(packed.labels, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(ids), generator=g)
    ids, lab = ids[order], lab[order]
    batches = []
    for i in range(0, len(ids) - batch_size + 1, batch_size):
        x = ids[i : i + batch_size, :-1]
        y = lab[i : i + batch_size, 1:]
        batches.append((x, y))
    return batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.get("seed", 1337))
    tok = BPETokenizer.load(cfg["tokenizer"])

    mc = PRESETS[cfg["model"]]
    model = Transformer(mc).to(device)
    load_checkpoint(cfg["init_from"], model, restore_rng=False, map_location=device)
    print(f"loaded base weights from {cfg['init_from']}")

    batches = load_sft_batches(cfg["data"], tok, mc.max_seq_len, cfg["batch_size"], cfg.get("seed", 1337))
    epochs = cfg.get("epochs", 2)
    total_steps = len(batches) * epochs
    optimizer = build_optimizer(model, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    )

    print(f"SFT: {len(batches)} batches/epoch x {epochs} epochs")
    model.train()
    step = 0
    t0 = time.time()
    for epoch in range(epochs):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            set_lr(optimizer, lr_at(step, cfg["lr"], cfg.get("warmup_steps", 100), total_steps))
            with autocast_ctx:
                _, loss = model(x, targets=y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            optimizer.step()
            step += 1
            if step % cfg.get("log_every", 20) == 0:
                print(f"epoch {epoch} step {step}/{total_steps} | loss {loss.item():.4f} "
                      f"| {time.time() - t0:.0f}s")

    out = Path(cfg["out_dir"]) / "sft_final.pt"
    save_checkpoint(out, step, model, optimizer, extra={"config": cfg})
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
