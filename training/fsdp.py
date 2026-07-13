"""Distributed wrapping: DDP for models that fit per-GPU, FSDP2 for the 350M
run (and anything bigger).

FSDP2 (`fully_shard`) shards parameters, grads, and optimizer state across
ranks (ZeRO-3 semantics) and reassembles each Block's parameters just-in-time
via all-gather. We shard per-Block so communication overlaps with compute of
the previous block; the embedding/head stay in the root shard group.
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist

from model.transformer import Block, Transformer


def init_distributed() -> tuple[int, int, int]:
    """Return (rank, local_rank, world_size); no-op (0,0,1) without torchrun."""
    if "RANK" not in os.environ:
        return 0, 0, 1
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, local_rank, dist.get_world_size()


def wrap_ddp(model: Transformer, local_rank: int) -> torch.nn.Module:
    from torch.nn.parallel import DistributedDataParallel as DDP

    device_ids = [local_rank] if torch.cuda.is_available() else None
    return DDP(model, device_ids=device_ids)


def wrap_fsdp2(model: Transformer) -> torch.nn.Module:
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.blocks:
        fully_shard(block, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    return model


def wrap_model(model: Transformer, strategy: str, local_rank: int) -> torch.nn.Module:
    if strategy == "ddp":
        return wrap_ddp(model, local_rank)
    if strategy == "fsdp":
        return wrap_fsdp2(model)
    if strategy == "none":
        return model
    raise ValueError(f"unknown parallel strategy: {strategy}")
