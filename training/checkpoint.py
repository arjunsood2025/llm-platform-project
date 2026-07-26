"""Checkpointing with deterministic resume.

The resume test is bitwise: train N steps straight vs train k, checkpoint,
restore in a fresh process, train N-k — the loss sequences must match exactly.
That requires capturing *all* state: model, optimizer moments, LR step count,
the dataset cursor, and every RNG stream (python/torch CPU/CUDA).
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """Peel off DDP (`.module`) and torch.compile (`._orig_mod`) wrappers so the
    state_dict keys are the bare model's — a compiled model otherwise prefixes
    every key with `_orig_mod.`, which won't load into an uncompiled model."""
    m = model.module if hasattr(model, "module") else model
    return getattr(m, "_orig_mod", m)


def _strip_compile_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Drop a leading `_orig_mod.` from keys of checkpoints saved from a compiled
    model, so they load into an uncompiled one (SFT/DPO/eval). No-op otherwise."""
    if any(k.startswith("_orig_mod.") for k in state_dict):
        return {k.replace("_orig_mod.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def load_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    path: str | Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    dataset_state: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _unwrap(model)  # unwrap DDP + torch.compile -> bare-model keys
    payload = {
        "step": step,
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "dataset": dataset_state,
        "rng": rng_state(),
        "extra": extra or {},
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # atomic: never leave a torn checkpoint


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    dataset: Optional[Any] = None,
    restore_rng: bool = True,
    map_location: str = "cpu",
) -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    raw = _unwrap(model)
    raw.load_state_dict(_strip_compile_prefix(payload["model"]))
    if optimizer is not None and payload.get("optimizer"):
        optimizer.load_state_dict(payload["optimizer"])
    if dataset is not None and payload.get("dataset"):
        dataset.load_state_dict(payload["dataset"])
    if restore_rng and payload.get("rng"):
        load_rng_state(payload["rng"])
    return payload
