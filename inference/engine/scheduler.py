"""Continuous-batching scheduler.

Static batching waits for a whole batch to finish before admitting new work;
one long generation stalls every slot. Continuous batching re-plans *every
step*: finished sequences leave, waiting ones join, so the GPU always runs a
full batch. Policy here (vLLM-v0-style):

  * decode-first: all RUNNING sequences get their next-token slot; if blocks
    run out, preempt the most recently admitted sequence (recompute later —
    its blocks are freed and its generated tokens folded into the prompt).
  * then admit WAITING prefills FCFS under two budgets: max_batch_tokens
    (prefill chunk cost cap per step) and max_seqs.
"""
from __future__ import annotations

import enum
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from inference.engine.block_manager import BlockManager, BlockTable
from inference.engine.sampler import SamplingParams


class Status(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    seq_id: int
    prompt_ids: list[int]
    params: SamplingParams
    output_ids: list[int] = field(default_factory=list)
    num_generated: int = 0       # survives preemption (output_ids does not)
    table: BlockTable = field(default_factory=BlockTable)
    num_cached: int = 0          # prompt tokens whose KV came from prefix cache
    status: Status = Status.WAITING
    finish_reason: Optional[str] = None
    arrival_time: float = 0.0
    first_token_time: Optional[float] = None

    @property
    def all_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def context_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)


@dataclass
class StepPlan:
    prefill: list[Sequence] = field(default_factory=list)
    decode: list[Sequence] = field(default_factory=list)
    # KV copies required by copy-on-write this step: (src_block, dst_block)
    cow_copies: list[tuple[int, int]] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.prefill and not self.decode


class Scheduler:
    def __init__(self, block_manager: BlockManager, max_seqs: int = 64,
                 max_batch_tokens: int = 2048, max_model_len: int = 2048):
        self.bm = block_manager
        self.max_seqs = max_seqs
        self.max_batch_tokens = max_batch_tokens
        self.max_model_len = max_model_len
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []     # in admission order
        self._ids = itertools.count()
        self.n_preemptions = 0

    def add(self, prompt_ids: list[int], params: SamplingParams, arrival_time: float = 0.0) -> Sequence:
        seq = Sequence(next(self._ids), list(prompt_ids), params, arrival_time=arrival_time)
        self.waiting.append(seq)
        return seq

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt_last(self) -> None:
        """Recompute-style preemption: victim loses its blocks; its generated
        tokens become part of the prompt so no work is lost, then it waits.
        num_generated keeps counting across the fold so max_tokens still binds."""
        victim = self.running.pop()
        self.bm.free_table(victim.table)
        victim.prompt_ids = victim.all_ids
        victim.output_ids = []
        victim.num_cached = 0
        victim.status = Status.WAITING
        self.waiting.appendleft(victim)
        self.n_preemptions += 1

    def schedule(self) -> StepPlan:
        plan = StepPlan()

        # 1) decode slots for everything already running (preempt if needed)
        for seq in list(self.running):
            if seq.status is not Status.RUNNING:
                continue  # preempted earlier in this same loop
            while not self.bm.can_append(seq.table):
                if self.running[-1] is seq:
                    # nothing younger to evict: evict seq itself
                    self._preempt_last()
                    break
                self._preempt_last()
            if seq.status is Status.RUNNING:
                slot, cow = self.bm.append_slot(seq.table)
                if cow:
                    plan.cow_copies.append(cow)
                plan.decode.append(seq)

        # 2) admit new prefills FCFS under budgets
        budget = self.max_batch_tokens - len(plan.decode)
        while self.waiting and len(self.running) < self.max_seqs:
            seq = self.waiting[0]
            new_tokens = len(seq.prompt_ids)  # prefix-cache hits refund below
            if new_tokens > self.max_model_len:
                self.waiting.popleft()
                seq.status = Status.FINISHED
                seq.finish_reason = "prompt_too_long"
                continue
            if new_tokens > budget or not self.bm.can_allocate(new_tokens):
                break
            self.waiting.popleft()
            seq.table, seq.num_cached = self.bm.allocate_prompt(seq.prompt_ids)
            # a fully-cached prompt still needs its last token recomputed to
            # produce logits for sampling
            seq.num_cached = min(seq.num_cached, len(seq.prompt_ids) - 1)
            budget -= len(seq.prompt_ids) - seq.num_cached
            seq.status = Status.RUNNING
            self.running.append(seq)
            plan.prefill.append(seq)

        return plan

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = Status.FINISHED
        seq.finish_reason = reason
        self.bm.free_table(seq.table)
        if seq in self.running:
            self.running.remove(seq)
