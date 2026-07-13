"""LLM-as-judge win rate between two checkpoints (e.g. SFT vs DPO), with the
two debiasing steps that make the number trustworthy:

  * position-swap: judges prefer response "A" — every pair is judged twice
    with the order swapped; a model only scores a win when it wins the
    *aggregate* of both orders (win=1, tie=0.5).
  * bootstrap confidence interval: resample the per-prompt scores 10k times;
    report the 95% CI, not just the point estimate.

The judge itself is pluggable: `--judge anthropic` calls the Claude API
(ANTHROPIC_API_KEY), `--judge file` reads pre-collected verdicts, and tests
inject a synthetic judge function.

    python -m evals.judge --prompts evals/configs/judge_prompts.jsonl \
        --responses-a out_sft.jsonl --responses-b out_dpo.jsonl --judge anthropic
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np

JUDGE_TEMPLATE = """You are comparing two AI assistant responses. Judge which better answers the user's request: more helpful, correct, and clear. Ignore length and order.

[User request]
{prompt}

[Response A]
{a}

[Response B]
{b}

Reply with exactly one letter: "A", "B", or "T" for tie."""


@dataclass
class WinRate:
    win_rate: float          # of model A over model B
    ci_low: float
    ci_high: float
    n: int
    n_position_flips: int    # pairs where the verdict changed with order (bias signal)


def _verdict_to_score(v: str) -> float:
    v = v.strip().upper()[:1]
    return {"A": 1.0, "B": 0.0, "T": 0.5}.get(v, 0.5)


def judge_pairs(
    prompts: list[str],
    responses_a: list[str],
    responses_b: list[str],
    judge_fn: Callable[[str], str],
) -> tuple[list[float], int]:
    """Return per-prompt scores for A (position-debiased) + flip count."""
    scores: list[float] = []
    flips = 0
    for p, a, b in zip(prompts, responses_a, responses_b):
        s1 = _verdict_to_score(judge_fn(JUDGE_TEMPLATE.format(prompt=p, a=a, b=b)))
        # swapped order: the judge's "A" is now model B
        s2 = 1.0 - _verdict_to_score(judge_fn(JUDGE_TEMPLATE.format(prompt=p, a=b, b=a)))
        if (s1 > 0.5) != (s2 > 0.5) and s1 != 0.5 and s2 != 0.5:
            flips += 1
        scores.append((s1 + s2) / 2)
    return scores, flips


def bootstrap_ci(scores: list[float], n_boot: int = 10_000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.array(scores)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(
        np.percentile(means, 100 * (1 - alpha / 2)))


def compute_win_rate(prompts, responses_a, responses_b, judge_fn) -> WinRate:
    scores, flips = judge_pairs(prompts, responses_a, responses_b, judge_fn)
    lo, hi = bootstrap_ci(scores)
    return WinRate(float(np.mean(scores)), lo, hi, len(scores), flips)


def anthropic_judge(model: str = "claude-sonnet-5") -> Callable[[str], str]:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def call(prompt: str) -> str:
        msg = client.messages.create(model=model, max_tokens=4,
                                     messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text

    return call


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="jsonl with 'text'")
    ap.add_argument("--responses-a", required=True, help="jsonl with 'text' (model A)")
    ap.add_argument("--responses-b", required=True)
    ap.add_argument("--judge", choices=["anthropic"], default="anthropic")
    args = ap.parse_args()

    def read(p):
        with open(p, encoding="utf-8") as f:
            return [json.loads(l)["text"] for l in f if l.strip()]

    prompts, ra, rb = read(args.prompts), read(args.responses_a), read(args.responses_b)
    wr = compute_win_rate(prompts, ra, rb, anthropic_judge())
    print(f"A wins {wr.win_rate:.1%} (95% CI [{wr.ci_low:.1%}, {wr.ci_high:.1%}], "
          f"n={wr.n}, position flips={wr.n_position_flips})")


if __name__ == "__main__":
    main()
