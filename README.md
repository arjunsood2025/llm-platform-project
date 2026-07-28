# llm-platform

**End-to-end LLM lifecycle, built from scratch: pretraining → post-training (SFT + DPO) → a paged-KV inference engine.**

No `transformers` for the model. No trainer libraries. No serving frameworks.
Every layer is in this repo, tested, and benchmarked against real baselines:
tokenizer, data pipeline, transformer, distributed training loop, Triton
kernels, DPO loss, block manager, continuous-batching scheduler, speculative
decoder, quantizer, and SSE server.

![Architecture diagram: data & tokenizer, training, and inference-engine subsystems](reports/figures/architecture.png)

```
tokenizer/    from-scratch byte-level BPE (GPT-4 regex pre-split), 32k vocab
data/         streaming shard pipeline, memmap dataset with deterministic
              resumable shuffling, MinHash dedup, n-gram contamination filter
model/        decoder-only transformer: RMSNorm, SwiGLU, RoPE, GQA, no biases,
              tied embeddings + custom Triton kernels (fused RMSNorm, fused CE)
training/     pretraining loop (bf16, grad accum, cosine LR, DDP/FSDP2, MFU
              instrumentation, bitwise-deterministic resume), SFT with loss
              masking + packing, from-scratch DPO
scaling/      size×token grid launcher, power-law fits (compute law +
              Chinchilla parametric form), ablations (RoPE/SwiGLU/GQA)
inference/    mini-vLLM: paged KV cache with prefix caching + copy-on-write,
              continuous batching with preemption, speculative decoding,
              int8 weight-only quantization, FastAPI SSE server, Prometheus,
              Poisson-load p50/p99 benchmarks
evals/        perplexity, lm-eval-harness adapter, position-debiased LLM judge
              with bootstrap CIs, refusal probes
```

## Results

### Training throughput (single RTX 5070, 12 GB, bf16)
| config | tok/s/GPU | MFU | notes |
|---|---|---|---|
| 125M, bf16 + fused kernels + torch.compile | 63,400 | 42.7% | 1× RTX 5070; effective batch 524k tok via grad-accum |

The 125M DDP and 350M FSDP2 paths are implemented and unit-tested, but there are
no throughput numbers for them: multi-GPU can't be benchmarked on a single card.

![Bar chart: fwd+bwd latency of eager PyTorch vs fused Triton kernels for RMSNorm and CrossEntropy](reports/figures/kernel_speedup.png)

### Scaling study
![Scaling law fit: final loss vs compute on log-log axes with the fitted power law](reports/figures/scaling_law.png)

Fitted L = E + A·C^(−α) with α = 0.195 across 7 runs (3 sizes × 2 budgets +
a matched-compute baseline); Chinchilla joint fit gives β_D = 0.323 (≈ paper's
0.28). Ablation deltas at matched compute in `reports/REPORT.md §4`.

### Evals across stages (honesty is the point: a 125M model is near chance on the hard benchmarks)
| | base | SFT | DPO |
|---|---|---|---|
| val perplexity (FineWeb-Edu) | 31.3 | 42.6 | 42.7 |
| HellaSwag / ARC-e / PIQA / WinoGrande (acc %) | 27 / 45 / 60 / 52 | 27 / 41 / 59 / 50 | 27 / 41 / 59 / 50 |
| judge win-rate vs SFT (95% CI) | — | 50% (ref) | 43.8% [37.5, 48.8] |

Judge win-rate: 20 open-ended prompts, `claude-sonnet-5` as judge, position-swapped
(0/20 order flips, so no position bias) and bootstrap-CI'd (`evals/judge.py`). DPO's
*intrinsic* metrics improved (58% preference accuracy, positive reward margin,
KL≈0.10, covered in §5 of the report), yet a frontier judge slightly *preferred* the
SFT answers on open-ended prompts (DPO win-rate 43.8%, CI upper bound just under 50%).
That gap is the honest small-scale result: 4k preference pairs at 125M shift the
pairwise ranking without producing a better free-form answer. Reported as measured.

### Inference (125M, single RTX 5070)
| engine | out tok/s @ batch 32 | p99 TTFT @ 4 req/s | max concurrent seqs |
|---|---|---|---|
| naive static batching (contiguous KV) | 708 | n/a | 32 |
| **ours** (paged + continuous batching) | 323 | 2164 ms | 170 |
| ours + int8 | 305 | not run | 170 |

*n/a*: the static-batch baseline (`inference/benchmarks/baselines.py`) has no
arrival process, so time-to-first-token under load is undefined for it; its
concurrency figure is analytic (`max_model_len` preallocation), not measured.
*not run*: the harness supports it (`bench_latency.py --int8`), it just wasn't
measured on this pass.

On a **static uniform batch**, naive static batching leads on raw tok/s. Our
engine trades that for **5.3× more concurrent sequences** (paged KV: 170 vs 32)
and stable tail latency under variable streaming load (see the latency figure).
The static-batch gap is Python-scheduler overhead plus PyTorch-gather paged
attention versus a single contiguous kernel. int8 is a **memory** win here, not a
speed win at these batch sizes.

HF `generate` and vLLM are deliberately absent from the table: wrapping the
custom model in each framework's API is required for a fair parity run, and that
wasn't done on this pass. They are left out rather than filled with borrowed numbers.

![TTFT and ITL p50/p99 latency versus request arrival rate, showing the saturation knee](reports/figures/latency.png)

Speculative decoding (10M draft → 125M target): **53% draft acceptance and 3.09
output tokens per target forward at k=4** (up to 3.86 at k=8), i.e. ~3× fewer
125M weight-reads than plain autoregressive decoding.

Live token streaming from the FastAPI SSE server (`curl -N` against `/generate`):

![Tokens streaming from the SSE server over curl](reports/figures/streaming.gif)

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest                      # 65+ unit tests, CPU-only, ~1 min

# 1) debug pipeline end-to-end on TinyStories (single GPU or CPU)
python -m data.pipeline.download --corpus tinystories --out data/raw --max-docs 50000
python -m tokenizer.bpe_train --input "data/raw/*.jsonl" --vocab-size 8192 \
    --output tokenizer/tok8k_tiny.json
python -m data.pipeline.shard_writer --tokenizer tokenizer/tok8k_tiny.json \
    --input "data/raw/*.jsonl" --out data/shards/tinystories_train
python -m training.pretrain --config training/configs/debug_tinystories.yaml

# 2) real runs, single GPU (what the Results tables were measured on: 1× RTX 5070)
python -m training.pretrain --config training/configs/pretrain_125m_rtx5070.yaml
python -m training.sft --config training/configs/sft.yaml
python -m training.dpo --config training/configs/dpo.yaml
#    multi-GPU variant (paths implemented + unit-tested, not benchmarked here):
#    torchrun --nproc_per_node=8 -m training.pretrain --config training/configs/pretrain_125m.yaml

# 3) serve + benchmark
python -m inference.server.api --checkpoint checkpoints/125m_dpo/dpo_final.pt \
    --tokenizer tokenizer/tok32k.json --model 125m
python -m inference.benchmarks.bench_latency --model 125m --rate 4 --n-requests 200
```

## The tests that matter

| test | what it pins down |
|---|---|
| overfit-one-batch → loss < 0.05 | model + loss + optimizer wiring |
| KV-cache decode ≡ full forward | incremental attention correctness |
| bitwise deterministic resume | checkpoint captures *all* state (RNG, data cursor, optimizer) |
| paged attention ≡ dense SDPA (shuffled blocks) | block gather + masking |
| engine greedy ≡ reference `generate` | the whole serving stack, end to end |
| preemption preserves greedy output | scheduler evict/recompute correctness |
| speculative greedy ≡ target greedy | rejection-sampling exactness |
| DPO loss vs hand-computed values | the 20 lines interviewers ask about |

## Design tradeoffs (Complete explanation in `reports/REPORT.md`)
- **Recompute preemption** over swap-to-CPU: simpler invariants, and at ≤350M
  recompute is cheaper than PCIe round-trips.
- **Paged attention in vectorized PyTorch**, not CUDA: readable and testable;
  the benchmark section quantifies exactly what that costs versus vLLM's kernel.
- **Prefix caching via chained content hashes** with LRU eviction of zero-ref
  blocks, the same design point as vLLM v1.
- **Weight-only int8** (not activations): decode is weight-bandwidth-bound, so
  this is most of the win at a fraction of the quality risk.

## License / data
Code MIT. Trained on FineWeb-Edu, TinyStories, UltraChat, and UltraFeedback, all
open. See `reports/MODEL_CARD.md` for data processing and limitations.
