"""Streaming, resumable pretraining dataset over memory-mapped token shards.

Key properties:
  * Zero-copy reads: shards are `np.memmap`ed; the OS page cache does the work.
  * Deterministic shuffling: sample order for epoch e is a numpy permutation
    seeded with (seed, e) — every rank computes the same permutation and takes
    a strided slice, so DDP ranks never overlap.
  * Resumable: `state_dict()`/`load_state_dict()` capture (epoch, cursor);
    resuming mid-epoch replays the exact same sample sequence, which is what
    makes deterministic-resume training tests possible.

Samples are fixed windows: x = tokens[i : i+T], y = tokens[i+1 : i+T+1],
windows spaced `seq_len` apart over the concatenated corpus (GPT-2 style —
documents are already joined with <|endoftext|>).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class PretrainDataset:
    def __init__(
        self,
        shard_dir: str | Path,
        seq_len: int,
        batch_size: int,
        seed: int = 1337,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
    ):
        self.dir = Path(shard_dir)
        meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        dtype = np.dtype(meta["dtype"])
        self.mmaps = [
            np.memmap(self.dir / s["file"], dtype=dtype, mode="r", shape=(s["tokens"],))
            for s in meta["shards"]
        ]
        self.shard_sizes = np.array([s["tokens"] for s in meta["shards"]], dtype=np.int64)
        self.shard_offsets = np.concatenate([[0], np.cumsum(self.shard_sizes)])
        self.total_tokens = int(self.shard_offsets[-1])

        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.device = device

        # Non-overlapping windows; last partial window dropped (needs +1 target).
        self.n_samples = (self.total_tokens - 1) // seq_len
        if self.n_samples < batch_size * world_size:
            raise ValueError("corpus too small for one global batch")

        self.epoch = 0
        self.cursor = 0  # index into this rank's slice of the epoch permutation
        self._perm = self._make_perm(0)

    # ------------------------------------------------------------------ order

    def _make_perm(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng((self.seed, epoch))
        perm = rng.permutation(self.n_samples)
        return perm[self.rank :: self.world_size]  # this rank's strided slice

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "cursor": self.cursor, "seed": self.seed}

    def load_state_dict(self, state: dict) -> None:
        assert state["seed"] == self.seed, "resuming with a different data seed"
        self.epoch = state["epoch"]
        self.cursor = state["cursor"]
        self._perm = self._make_perm(self.epoch)

    # ------------------------------------------------------------------- read

    def _read_window(self, start: int, length: int) -> np.ndarray:
        """Read tokens[start : start+length] across shard boundaries."""
        out = np.empty(length, dtype=np.int64)
        got = 0
        while got < length:
            si = int(np.searchsorted(self.shard_offsets, start + got, side="right") - 1)
            local = start + got - int(self.shard_offsets[si])
            take = min(length - got, int(self.shard_sizes[si]) - local)
            out[got : got + take] = self.mmaps[si][local : local + take]
            got += take
        return out

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x, y) each of shape (batch_size, seq_len)."""
        xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        for b in range(self.batch_size):
            if self.cursor >= len(self._perm):
                self.epoch += 1
                self.cursor = 0
                self._perm = self._make_perm(self.epoch)
            start = int(self._perm[self.cursor]) * self.seq_len
            self.cursor += 1
            window = self._read_window(start, self.seq_len + 1)
            xs[b], ys[b] = window[:-1], window[1:]
        x = torch.from_numpy(xs)
        y = torch.from_numpy(ys)
        if str(self.device) != "cpu":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y
