"""Pretraining loop: bf16 autocast, gradient accumulation, cosine LR with
warmup, grad clipping, DDP/FSDP, tokens/sec + MFU instrumentation, W&B
logging, and deterministic checkpoint/resume.

Single GPU / CPU debug:
    python -m training.pretrain --config training/configs/debug_tinystories.yaml
Multi-GPU:
    torchrun --nproc_per_node=8 -m training.pretrain --config training/configs/pretrain_350m_fsdp.yaml
Resume:
    ... --resume checkpoints/350m/step_20000.pt
"""
from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from data.pipeline.dataset import PretrainDataset
from model.config import PRESETS, ModelConfig
from model.transformer import Transformer
from training.checkpoint import load_checkpoint, save_checkpoint
from training.fsdp import init_distributed, wrap_model
from training.mfu import mfu as compute_mfu
from training.optim import build_optimizer, lr_at, set_lr


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("parallel", "none")
    cfg.setdefault("grad_accum", 1)
    cfg.setdefault("grad_clip", 1.0)
    cfg.setdefault("weight_decay", 0.1)
    cfg.setdefault("warmup_steps", int(0.01 * cfg["total_steps"]))
    cfg.setdefault("eval_every", 1000)
    cfg.setdefault("eval_batches", 50)
    cfg.setdefault("ckpt_every", 2000)
    cfg.setdefault("log_every", 20)
    cfg.setdefault("seed", 1337)
    cfg.setdefault("gpu", "a100")
    cfg.setdefault("wandb_project", None)
    cfg.setdefault("compile", False)
    return cfg


def build_model_config(cfg: dict) -> ModelConfig:
    mc = PRESETS[cfg["model"]]
    overrides = {k: cfg[k] for k in ("vocab_size", "max_seq_len", "pos_emb", "mlp") if k in cfg}
    if "n_kv_heads_override" in cfg:  # MHA-vs-GQA ablation
        overrides["n_kv_heads"] = cfg["n_kv_heads_override"]
    if "mlp" in overrides:
        overrides["d_ff"] = 0  # re-derive: SwiGLU and GELU size hidden differently
    return replace(mc, **overrides) if overrides else mc


@torch.no_grad()
def eval_loss(model, ds: PretrainDataset, n_batches: int, autocast_ctx) -> float:
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = ds.next_batch()
        with autocast_ctx:
            _, loss = model(x, targets=y)
        total += loss.item()
    model.train()
    return total / n_batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    rank, local_rank, world_size = init_distributed()
    is_main = rank == 0
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"] + rank)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    mc = build_model_config(cfg)
    model = Transformer(mc).to(device)
    if cfg["compile"]:
        model = torch.compile(model)
    model = wrap_model(model, cfg["parallel"], local_rank)
    raw_model = model.module if hasattr(model, "module") else model

    optimizer = build_optimizer(model, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train_ds = PretrainDataset(
        cfg["train_data"], mc.max_seq_len, cfg["batch_size"],
        seed=cfg["seed"], rank=rank, world_size=world_size, device=device,
    )
    val_ds = PretrainDataset(
        cfg["val_data"], mc.max_seq_len, cfg["batch_size"],
        seed=cfg["seed"] + 999, rank=rank, world_size=world_size, device=device,
    )

    start_step = 0
    if args.resume:
        payload = load_checkpoint(args.resume, model, optimizer, train_ds)
        start_step = payload["step"]
        if is_main:
            print(f"resumed from {args.resume} at step {start_step}")

    use_wandb = bool(cfg["wandb_project"]) and is_main
    if use_wandb:
        import wandb

        wandb.init(project=cfg["wandb_project"], config=cfg)

    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16) if torch.cuda.is_available() else nullcontext()
    )
    tokens_per_step = cfg["batch_size"] * mc.max_seq_len * cfg["grad_accum"] * world_size
    if is_main:
        print(f"model {cfg['model']}: {mc.n_params():,} params | "
              f"{tokens_per_step:,} tokens/step | {cfg['total_steps']} steps "
              f"= {tokens_per_step * cfg['total_steps'] / 1e9:.2f}B tokens")

    model.train()
    t0 = time.time()
    for step in range(start_step, cfg["total_steps"]):
        lr = lr_at(step, cfg["lr"], cfg["warmup_steps"], cfg["total_steps"])
        set_lr(optimizer, lr)

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(cfg["grad_accum"]):
            x, y = train_ds.next_batch()
            # DDP: skip grad sync on all but the last micro-batch
            sync = nullcontext()
            if hasattr(model, "no_sync") and micro < cfg["grad_accum"] - 1:
                sync = model.no_sync()
            with sync, autocast_ctx:
                _, loss = model(x, targets=y)
            (loss / cfg["grad_accum"]).backward()
            loss_acc += loss.item() / cfg["grad_accum"]
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()

        if is_main and (step + 1) % cfg["log_every"] == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.time() - t0
            t0 = time.time()
            tps = tokens_per_step * cfg["log_every"] / dt / world_size
            m = compute_mfu(mc, mc.max_seq_len, tps, cfg["gpu"])
            mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            print(f"step {step + 1:6d} | loss {loss_acc:.4f} | lr {lr:.2e} | "
                  f"gnorm {grad_norm:.2f} | {tps:,.0f} tok/s/gpu | MFU {m:.1%} | mem {mem:.1f}GB")
            if use_wandb:
                import wandb

                wandb.log({"loss": loss_acc, "lr": lr, "grad_norm": grad_norm,
                           "tok_per_sec_per_gpu": tps, "mfu": m}, step=step + 1)

        if (step + 1) % cfg["eval_every"] == 0:
            vl = eval_loss(model, val_ds, cfg["eval_batches"], autocast_ctx)
            if is_main:
                print(f"step {step + 1:6d} | val loss {vl:.4f}")
                if use_wandb:
                    import wandb

                    wandb.log({"val_loss": vl}, step=step + 1)

        if is_main and (step + 1) % cfg["ckpt_every"] == 0:
            p = Path(cfg["out_dir"]) / f"step_{step + 1:06d}.pt"
            save_checkpoint(p, step + 1, model, optimizer, train_ds.state_dict(),
                            extra={"config": cfg})
            print(f"checkpoint -> {p}")

    if is_main:
        p = Path(cfg["out_dir"]) / "final.pt"
        save_checkpoint(p, cfg["total_steps"], model, optimizer, train_ds.state_dict(),
                        extra={"config": cfg})
        print(f"final checkpoint -> {p}")


if __name__ == "__main__":
    main()
