"""Launch the scaling grid: model sizes x token budgets, plus the ablation
grid at one fixed size, all driven off one spec YAML. Each run is a normal
`training.pretrain` invocation with a generated config; final val loss is
read back from the checkpoint and appended to scaling/results.csv.

    python -m scaling.grid_runs.launch_grid --spec scaling/grid_runs/grid.yaml
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from model.config import PRESETS

GENERATED = Path("scaling/grid_runs/generated")
RESULTS = Path("scaling/results.csv")


def make_config(spec: dict, size: str, tokens: int, variant: dict | None = None) -> Path:
    name = f"{size}_{tokens // 1_000_000}M" + ("".join(f"_{v}" for v in (variant or {}).values()))
    mc = PRESETS[size]
    tokens_per_step = spec["batch_size"] * mc.max_seq_len * spec.get("grad_accum", 1)
    cfg = {
        "model": size,
        "train_data": spec["train_data"],
        "val_data": spec["val_data"],
        "out_dir": f"checkpoints/grid/{name}",
        "batch_size": spec["batch_size"],
        "grad_accum": spec.get("grad_accum", 1),
        "lr": spec.get("lr", 6e-4),
        "total_steps": max(tokens // tokens_per_step, 1),
        "parallel": spec.get("parallel", "none"),
        "wandb_project": spec.get("wandb_project"),
        "eval_every": 10 ** 9,  # grid runs eval once, at the end (below)
        "ckpt_every": 10 ** 9,
    }
    cfg.update(variant or {})
    GENERATED.mkdir(parents=True, exist_ok=True)
    p = GENERATED / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def final_val_loss(cfg_path: Path) -> float:
    """Load the run's final checkpoint and evaluate held-out loss."""
    from contextlib import nullcontext

    from data.pipeline.dataset import PretrainDataset
    from model.transformer import Transformer
    from training.checkpoint import load_checkpoint
    from training.pretrain import build_model_config, eval_loss, load_config

    cfg = load_config(str(cfg_path))
    mc = build_model_config(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Transformer(mc).to(device)
    load_checkpoint(Path(cfg["out_dir"]) / "final.pt", model, restore_rng=False,
                    map_location=device)
    ds = PretrainDataset(cfg["val_data"], mc.max_seq_len, cfg["batch_size"], device=device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    return eval_loss(model, ds, cfg["eval_batches"], ctx)


def append_result(row: dict) -> None:
    RESULTS.parent.mkdir(exist_ok=True)
    exists = RESULTS.exists()
    with RESULTS.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "model", "params", "tokens", "val_loss"])
        if not exists:
            w.writeheader()
        w.writerow(row)


def run(cfg_path: Path, size: str, tokens: int) -> None:
    print(f"=== {cfg_path.stem} ===")
    subprocess.run([sys.executable, "-m", "training.pretrain", "--config", str(cfg_path)],
                   check=True)
    loss = final_val_loss(cfg_path)
    append_result({
        "name": cfg_path.stem, "model": size, "params": PRESETS[size].n_params(),
        "tokens": tokens, "val_loss": f"{loss:.4f}",
    })
    print(f"=== {cfg_path.stem}: val_loss {loss:.4f} ===")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="scaling/grid_runs/grid.yaml")
    args = ap.parse_args()
    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))

    for size in spec["sizes"]:
        for tokens in spec["token_budgets"][size]:
            run(make_config(spec, size, tokens), size, tokens)

    ab = spec.get("ablations")
    if ab:
        size, tokens = ab["size"], ab["tokens"]
        for variant in ab["variants"]:  # e.g. {"pos_emb": "learned"} — needs
            # ModelConfig plumbing via preset overrides in pretrain
            run(make_config(spec, size, tokens, variant), size, tokens)


if __name__ == "__main__":
    main()
