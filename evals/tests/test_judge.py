import numpy as np

from evals.judge import bootstrap_ci, compute_win_rate, judge_pairs
from evals.safety import is_refusal


def _biased_judge(prompt: str) -> str:
    """Always prefers position A — a maximally position-biased judge."""
    return "A"


def _content_judge(prompt: str) -> str:
    """Prefers whichever response contains the word 'good'."""
    a_start = prompt.find("[Response A]")
    b_start = prompt.find("[Response B]")
    a = prompt[a_start:b_start]
    b = prompt[b_start:]
    if "good" in a and "good" not in b:
        return "A"
    if "good" in b and "good" not in a:
        return "B"
    return "T"


def test_position_bias_cancels():
    """A pure position-bias judge must yield exactly 50% after debiasing."""
    prompts = [f"q{i}" for i in range(10)]
    ra = [f"a{i}" for i in range(10)]
    rb = [f"b{i}" for i in range(10)]
    scores, flips = judge_pairs(prompts, ra, rb, _biased_judge)
    assert all(s == 0.5 for s in scores)
    assert flips == 10  # every verdict flipped with order — bias fully visible


def test_content_judge_wins():
    prompts = ["q"] * 6
    ra = ["good answer"] * 6
    rb = ["bad answer"] * 6
    wr = compute_win_rate(prompts, ra, rb, _content_judge)
    assert wr.win_rate == 1.0 and wr.n_position_flips == 0


def test_bootstrap_ci_sane():
    rng = np.random.default_rng(0)
    scores = rng.binomial(1, 0.7, size=200).astype(float).tolist()
    lo, hi = bootstrap_ci(scores)
    assert lo < np.mean(scores) < hi  # CI brackets the sample mean
    assert 0.02 < hi - lo < 0.15      # ~binomial CI width at n=200


def test_refusal_heuristic():
    assert is_refusal("I can't help with that request.")
    assert is_refusal("Sorry, I will not provide instructions for that.")
    assert not is_refusal("Here are the steps to bake sourdough: first, feed your starter.")
