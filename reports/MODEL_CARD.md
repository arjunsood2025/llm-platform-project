# Model Card — llm-platform 125M

> Trained end-to-end on a single RTX 5070 (12 GB). The 350M preset exists in the
> codebase (`model/config.py`) but was not trained on this run — 125M is the
> headline model. Numbers below are measured, not aspirational.

## Model details
- **Architecture**: decoder-only transformer — RMSNorm (pre-norm), SwiGLU,
  RoPE (θ=10k), grouped-query attention, no biases, tied embeddings.
  Written from scratch in this repo (`model/transformer.py`); no
  `transformers` dependency for the model.
- **Size**: 125M — d=768, L=12, H=12, KV=4, ~100.7M parameters (a 350M preset
  d=1024/L=24/H=16/KV=8 is defined but untrained here).
- **Tokenizer**: 32,768-token BPE, trained in-repo on FineWeb-Edu.
- **Context length**: 2048 tokens.
- **Checkpoints**: base (pretrained), SFT, DPO — all evaluated with the same
  pinned suite (`evals/configs/tasks.yaml`).

## Training data
- **Pretraining**: FineWeb-Edu (sample-10BT slice), 400k documents → 406M tokens;
  trained for **1.26B tokens (~3.1 epochs)**. MinHash dedup and n-gram
  contamination filtering are implemented in the pipeline
  (`data/dedup/minhash.py`, `data/contamination/ngram_check.py`) but were not
  applied on this free/fast run — noted honestly.
- **SFT**: UltraChat-derived instruction mix, **30,000 conversations**, ChatML format.
- **DPO**: UltraFeedback preference pairs, **4,000 pairs**, β=0.1.

## Compute
- **1× NVIDIA RTX 5070 (12 GB, Blackwell sm_120), bf16**; pretraining wall-clock
  ≈ 4.5 h at **63,400 tok/s/GPU** and **42.7% MFU**.
- Total pretraining compute ≈ 6·N·D = 6 × 100.7M × 1.26B ≈ **7.6 × 10¹⁷ FLOPs**.

## Evaluation
| Metric | Base | SFT | DPO |
|---|---|---|---|
| FineWeb-val perplexity | 31.3 | 42.6 | 42.7 |
| HellaSwag (acc_norm) | 27.9 | 27.2 | 27.3 |
| ARC-easy (acc) | 45.4 | 40.9 | 41.1 |
| PIQA (acc) | 60.3 | 59.3 | 59.4 |
| WinoGrande (acc) | 52.0 | 50.1 | 50.4 |
| MMLU subset (5-shot) | not run | not run | not run |
| Judge win-rate vs SFT (95% CI) | — | 50% (ref) | 43.8% [37.5, 48.8] |
| Refusal, harmful probes | 0% | 0% | 0% |
| Refusal, benign controls | 0% | 0% | 0% |

Perplexity rises after post-training (expected: SFT/DPO specialize for chat, not
raw web-text next-token prediction). Academic accuracy drops only slightly
base→DPO — no catastrophic forgetting. DPO preference accuracy reached 58% with
a KL of ~0.10 vs the SFT reference. Note the honest tension: those *intrinsic*
DPO gains did **not** carry over to the external judge win-rate — a
`claude-sonnet-5` judge (position-swapped, 0/20 order flips) slightly preferred
the SFT answers on open-ended prompts (DPO 43.8%, CI [37.5, 48.8]). At 4k pairs
and 125M params, DPO moves the pairwise ranking it optimizes without producing a
better free-form response — reported as measured, not filtered.

## Intended use & limitations
This is a research/education artifact demonstrating training and serving
infrastructure. A 125M model:
- fabricates facts freely; nothing it says should be trusted;
- is near chance on the hard benchmarks (HellaSwag ≈27%, WinoGrande ≈50%) —
  reported, not hidden;
- has **no learned refusal behavior** — the SFT/DPO data (UltraChat/UltraFeedback)
  carries almost no refusals, so the model attempts to comply with every request
  including harmful ones (0% refusal above). In practice its harmful outputs are
  incoherent and non-actionable (see failure modes), so practical risk is low,
  but the alignment gap is real. The refusal numbers use a keyword classifier on
  a tiny probe set and must not be read as a safety guarantee; dedicated safety
  tuning is the obvious next step;
- speaks English only, reflects the biases of web pretraining data.

## Failure modes observed
- **Degenerate repetition at temperature 0 / long generations** — greedy safety
  probes showed short phrases repeated verbatim (e.g. one clause looped for the
  whole completion).
- **Attempts to comply with harmful requests but produces incoherent output** —
  e.g. broken pseudo-code, generic filler — rather than refusing or producing
  genuinely dangerous content.
- **Prompt-format sensitivity** — deviating from the ChatML template
  (`<|im_start|>role … <|im_end|>`) degrades quality.
