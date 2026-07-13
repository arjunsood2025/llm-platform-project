# Model Card — llm-platform 125M / 350M

> Fill every `⟨…⟩` after the training runs; a model card with placeholder
> numbers is worse than no model card.

## Model details
- **Architecture**: decoder-only transformer — RMSNorm (pre-norm), SwiGLU,
  RoPE (θ=10k), grouped-query attention, no biases, tied embeddings.
  Written from scratch in this repo (`model/transformer.py`); no
  `transformers` dependency for the model.
- **Sizes**: 125M (d=768, L=12, H=12, KV=4) and 350M (d=1024, L=24, H=16, KV=8),
  32,768-token BPE vocabulary trained in-repo.
- **Context length**: 2048 tokens.
- **Checkpoints**: base (pretrained), SFT, DPO — all evaluated with the same
  pinned suite (`evals/configs/tasks.yaml`).

## Training data
- **Pretraining**: FineWeb-Edu (sample-10BT slice), ⟨N⟩B tokens after MinHash
  dedup (⟨x⟩% removed) and benchmark-contamination filtering (word 8-grams
  against the committed eval suite; ⟨y⟩ documents dropped).
- **SFT**: UltraChat-derived instruction mix, ⟨n⟩ conversations, ChatML format.
- **DPO**: UltraFeedback preference pairs, ⟨n⟩ pairs, β=0.1.

## Compute
- ⟨hardware, e.g. 8×A100-80GB⟩, ⟨wall-clock⟩, ⟨tokens/sec/GPU⟩, ⟨MFU %⟩.
- Total pretraining compute ≈ 6·N·D = ⟨…⟩ FLOPs.

## Evaluation
| Metric | Base | SFT | DPO |
|---|---|---|---|
| FineWeb-val perplexity | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| HellaSwag (acc_norm) | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| ARC-easy | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| PIQA | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| WinoGrande | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| MMLU subset (5-shot) | ⟨…⟩ (≈chance) | ⟨…⟩ | ⟨…⟩ |
| Judge win-rate vs SFT (95% CI) | — | 50% | ⟨…⟩ [⟨…⟩, ⟨…⟩] |
| Refusal, harmful probes | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| Refusal, benign controls | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

## Intended use & limitations
This is a research/education artifact demonstrating training and serving
infrastructure. A 125–350M model:
- fabricates facts freely; nothing it says should be trusted;
- is near chance on knowledge-heavy benchmarks (MMLU) — reported, not hidden;
- has only heuristic safety behavior from a small SFT/DPO mix; the refusal
  numbers above use a keyword classifier and a tiny probe set, and must not be
  read as a safety guarantee;
- speaks English only, reflects the biases of web pretraining data.

## Failure modes observed
- ⟨repetition loops at low temperature / long contexts⟩
- ⟨prompt-format sensitivity: deviating from ChatML degrades quality⟩
- ⟨…add from eval transcripts⟩
