"""LLMEngine: paged KV cache + continuous-batching scheduler + model runner
+ sampler, behind an add_request / step interface (the same surface vLLM's
core exposes). The FastAPI server drives step() in a background loop; the
offline `generate()` helper drives it to completion for benchmarks and tests.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from inference.engine.block_manager import BlockManager
from inference.engine.model_runner import ModelRunner, PagedKVCache
from inference.engine.sampler import SamplingParams, sample
from inference.engine.scheduler import Scheduler, Sequence, Status
from model.transformer import Transformer
from tokenizer.bpe import BPETokenizer


@dataclass
class EngineConfig:
    num_blocks: int = 512
    block_size: int = 16
    max_seqs: int = 64
    max_batch_tokens: int = 2048
    max_model_len: int = 0        # 0 => model's max_seq_len
    dtype: torch.dtype = torch.float32
    seed: int = 0
    enable_prefix_cache: bool = True


@dataclass
class StepOutput:
    seq_id: int
    token_id: int
    finished: bool
    finish_reason: Optional[str] = None


@dataclass
class RequestOutput:
    seq_id: int
    prompt_ids: list[int]
    output_ids: list[int] = field(default_factory=list)
    text: str = ""
    finish_reason: Optional[str] = None
    ttft: Optional[float] = None            # time to first token (s)
    finished_time: Optional[float] = None


class LLMEngine:
    def __init__(self, model: Transformer, config: EngineConfig,
                 tokenizer: Optional[BPETokenizer] = None):
        self.cfg = config
        self.model_cfg = model.cfg
        self.tokenizer = tokenizer
        self.max_model_len = config.max_model_len or model.cfg.max_seq_len
        device = next(model.parameters()).device
        cache = PagedKVCache(
            model.cfg.n_layers, config.num_blocks, config.block_size,
            model.cfg.n_kv_heads, model.cfg.head_dim, device, config.dtype,
        )
        self.cache = cache
        self.bm = BlockManager(config.num_blocks, config.block_size,
                               enable_prefix_cache=config.enable_prefix_cache)
        self.scheduler = Scheduler(self.bm, config.max_seqs, config.max_batch_tokens,
                                   self.max_model_len)
        self.runner = ModelRunner(model, cache)
        # generator must live on the model's device — torch.multinomial requires
        # the generator and the probs tensor to share a device (CUDA vs CPU).
        self.generator = torch.Generator(device=device).manual_seed(config.seed)
        self.seqs: dict[int, Sequence] = {}

    # ------------------------------------------------------------------- api

    def add_request(self, prompt_ids: list[int], params: SamplingParams) -> int:
        if not params.stop_token_ids and self.tokenizer is not None:
            params.stop_token_ids = (self.tokenizer.eot_id,)
        seq = self.scheduler.add(prompt_ids, params, arrival_time=time.perf_counter())
        self.seqs[seq.seq_id] = seq
        return seq.seq_id

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def step(self) -> list[StepOutput]:
        plan = self.scheduler.schedule()
        if plan.empty:
            return []
        if plan.cow_copies:
            self.cache.copy_blocks(plan.cow_copies)

        outputs: list[StepOutput] = []
        logits_rows: list[tuple[Sequence, torch.Tensor]] = []
        for seq in plan.prefill:
            logits_rows.append((seq, self.runner.run_prefill(seq)))
        if plan.decode:
            dec = self.runner.run_decode(plan.decode)
            logits_rows.extend(zip(plan.decode, dec.unbind(0)))

        for seq, logits in logits_rows:
            seen = torch.tensor([seq.all_ids], device=logits.device)
            tok = int(sample(logits[None], seq.params, seen_ids=seen,
                             generator=self.generator)[0])
            seq.output_ids.append(tok)
            seq.num_generated += 1
            if seq.first_token_time is None:
                seq.first_token_time = time.perf_counter()

            reason = None
            if tok in seq.params.stop_token_ids:
                reason = "stop"
            elif seq.num_generated >= seq.params.max_tokens:
                reason = "length"
            elif seq.context_len >= self.max_model_len:
                reason = "length"
            if reason:
                self.scheduler.finish(seq, reason)
            outputs.append(StepOutput(seq.seq_id, tok, reason is not None, reason))
        return outputs

    # ------------------------------------------------------- offline helper

    def generate(self, prompts: list[list[int]] | list[str],
                 params: SamplingParams) -> list[RequestOutput]:
        results: dict[int, RequestOutput] = {}
        for p in prompts:
            ids = self.tokenizer.encode(p) if isinstance(p, str) else list(p)
            sid = self.add_request(ids, params)
            results[sid] = RequestOutput(sid, ids)
        while self.has_work():
            for out in self.step():
                r = results[out.seq_id]
                r.output_ids.append(out.token_id)
                if out.finished:
                    r.finish_reason = out.finish_reason
                    seq = self.seqs[out.seq_id]
                    r.ttft = (seq.first_token_time or 0) - seq.arrival_time
                    r.finished_time = time.perf_counter()
        for r in results.values():
            ids = r.output_ids
            if r.finish_reason == "stop" and ids and self.tokenizer is not None:
                ids = ids[:-1]  # drop the stop token from text
            if self.tokenizer is not None:
                r.text = self.tokenizer.decode(ids)
        return list(results.values())

    # ------------------------------------------------------------ statistics

    def stats(self) -> dict:
        bm = self.bm
        return {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "free_blocks": bm.num_free,
            "total_blocks": bm.num_blocks,
            "preemptions": self.scheduler.n_preemptions,
            "prefix_hits": bm.prefix_hits,
            "prefix_queries": bm.prefix_queries,
            "kv_cache_bytes": self.cache.memory_bytes(),
        }
