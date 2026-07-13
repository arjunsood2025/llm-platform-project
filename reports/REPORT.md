# llm-platform — Technical Report (skeleton)

Fill each section after its runs finish. Every figure has a generating script;
never paste a number that can't be regenerated.

## 1. System overview
**[FIGURE: architecture diagram]** — three boxes (data+tokenizer → training →
inference engine) with arrows for checkpoints/artifacts. Draw in draw.io or
excalidraw; export SVG to `reports/figures/architecture.svg`.

## 2. Data
Corpus sizes before/after dedup and contamination filtering (table).
Tokenizer compression: bytes/token vs tiktoken cl100k and GPT-2 (from
`tokenizer/verify.py`).

## 3. Training performance
Before/after optimization table (each row = one profiler-driven change):

| Change | tok/s/GPU | MFU | notes |
|---|---|---|---|
| baseline fp32, no fusion | | | |
| bf16 autocast | | | |
| fused RMSNorm (Triton) | | | |
| fused cross-entropy (Triton) | | | |
| torch.compile | | | |
| dataloader prefetch/pin | | | |
| activation ckpt (350m only) | | | tradeoff: mem vs recompute |

Kernel microbenchmarks (`model/kernels/bench.py`): eager vs fused, ms and ×.
**[FIGURE: loss curves]** — W&B export for all sizes, train+val.

## 4. Scaling study
`scaling/results.csv` + `fit_laws.py` output: fitted E, A, α; comparison to
Chinchilla/Kaplan exponents; caveats (small grid, one seed, token budgets).
**[FIGURE: reports/figures/scaling_law.png]** (auto-generated).
Ablation table: RoPE vs learned, SwiGLU vs GELU, GQA vs MHA — final val loss
at matched compute, 30m/600M tokens.

## 5. Post-training
SFT/DPO training curves; DPO reward margin + preference accuracy + KL(π‖ref).
Judge win-rate with bootstrap CI and position-flip count.
Regression table: base-capability benchmarks across stages (catch
catastrophic forgetting).

## 6. Inference engine
Throughput vs batch (1/8/32/128) for: naive static batching, our engine,
our engine + int8, HF generate, vLLM. Explain the vLLM gap (Python scheduler
overhead, PyTorch gather vs fused paged-attention kernel, no CUDA graphs).
**[FIGURE: TTFT/ITL p50-p99 under Poisson load, rate sweep]**
Speculative decoding: acceptance rate and end-to-end speedup vs k (table).
Paged-vs-contiguous max-concurrency table; prefix-cache hit rate on a
shared-system-prompt workload.
Int8: memory ×, latency ×, and eval-quality delta (perplexity + 2 benchmarks).

## 7. Design tradeoffs (write honestly)
Recompute-preemption vs swap; Python engine vs CUDA kernels; block size 16;
GQA ratio; recompute-style speculative verification; bf16 vs fp32 master
weights; what broke and how it was debugged.

## 8. With 10× compute
1.3B-param main run (~26B tokens Chinchilla), longer context via RoPE scaling,
multi-node FSDP + tensor parallel, RLHF with verifiable rewards (GSM8K-style),
fused paged-attention CUDA kernel + CUDA graphs for decode.
