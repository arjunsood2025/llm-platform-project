"""lm-eval-harness adapter: exposes our from-scratch model to EleutherAI's
lm-evaluation-harness so HellaSwag/ARC/PIQA/WinoGrande/MMLU run unmodified.

The harness needs two primitives from a model:
  * loglikelihood(context, continuation): sum log p(continuation | context)
    (+ whether the continuation is the greedy decode) — used by all
    multiple-choice tasks (they score each option and pick the max).
  * generate_until(context, stops): free-form generation for gen tasks.

Reproducibility: task list, few-shot counts, and seed are pinned in
`evals/configs/tasks.yaml` and committed.

    python -m evals.harness --checkpoint checkpoints/125m/final.pt --model 125m \
        --tokenizer tokenizer/tok32k.json --tasks hellaswag arc_easy piqa winogrande
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from model.config import PRESETS
from model.transformer import Transformer
from tokenizer.bpe import BPETokenizer
from training.checkpoint import load_checkpoint

try:
    from lm_eval.api.model import LM
    from lm_eval.api.instance import Instance

    HAS_LM_EVAL = True
except ImportError:
    HAS_LM_EVAL = False
    LM = object  # type: ignore


class OurLM(LM):  # type: ignore[misc]
    def __init__(self, model: Transformer, tokenizer: BPETokenizer, batch_size: int = 8):
        super().__init__()
        self.model = model.eval()
        self.tok = tokenizer
        self._device = next(model.parameters()).device
        self.max_len = model.cfg.max_seq_len
        self.batch_size = batch_size

    # --------------------------------------------------------------- helpers

    @torch.inference_mode()
    def _score(self, context_ids: list[int], continuation_ids: list[int]) -> tuple[float, bool]:
        ids = (context_ids + continuation_ids)[-self.max_len:]
        n_cont = min(len(continuation_ids), len(ids) - 1)
        x = torch.tensor([ids[:-1]], device=self._device)
        logits, _ = self.model(x)
        logp = F.log_softmax(logits[0, -n_cont:].float(), dim=-1)
        targets = torch.tensor(ids[-n_cont:], device=self._device)
        tok_logp = logp.gather(-1, targets[:, None]).squeeze(-1)
        greedy = bool((logp.argmax(-1) == targets).all())
        return float(tok_logp.sum()), greedy

    # ------------------------------------------------------- lm-eval interface

    def loglikelihood(self, requests: list["Instance"]) -> list[tuple[float, bool]]:
        out = []
        for req in requests:
            context, continuation = req.args
            ctx_ids = self.tok.encode(context) if context else [self.tok.eot_id]
            cont_ids = self.tok.encode_ordinary(continuation)
            out.append(self._score(ctx_ids, cont_ids))
        return out

    def loglikelihood_rolling(self, requests: list["Instance"]) -> list[float]:
        out = []
        for req in requests:
            (text,) = req.args
            ids = [self.tok.eot_id] + self.tok.encode_ordinary(text)
            out.append(self._score(ids[:1], ids[1:])[0])
        return out

    def generate_until(self, requests: list["Instance"]) -> list[str]:
        out = []
        for req in requests:
            context, gen_kwargs = req.args
            stops = gen_kwargs.get("until", [])
            max_new = gen_kwargs.get("max_gen_toks", 128)
            ids = torch.tensor([self.tok.encode(context)[-(self.max_len - max_new):]],
                               device=self._device)
            full = self.model.generate(ids, max_new_tokens=max_new, temperature=0.0,
                                       eos_id=self.tok.eot_id)
            text = self.tok.decode(full[0, ids.shape[1]:].tolist())
            for s in stops:
                idx = text.find(s)
                if idx != -1:
                    text = text[:idx]
            out.append(text)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", default="125m")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tasks", nargs="+",
                    default=["hellaswag", "arc_easy", "piqa", "winogrande"])
    ap.add_argument("--num-fewshot", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="cap examples per task (debug)")
    args = ap.parse_args()

    if not HAS_LM_EVAL:
        raise SystemExit("pip install lm-eval  (EleutherAI lm-evaluation-harness)")
    import lm_eval

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Transformer(PRESETS[args.model]).to(device).eval()
    load_checkpoint(args.checkpoint, model, restore_rng=False, map_location=device)
    tok = BPETokenizer.load(args.tokenizer)

    results = lm_eval.simple_evaluate(
        model=OurLM(model, tok),
        tasks=args.tasks,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        random_seed=0, numpy_random_seed=0, torch_random_seed=0,
    )
    for task, metrics in results["results"].items():
        print(f"{task:20s} {metrics}")


if __name__ == "__main__":
    main()
