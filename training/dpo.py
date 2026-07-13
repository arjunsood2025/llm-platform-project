"""Direct Preference Optimization, implemented from scratch.

DPO's insight: the RLHF objective (maximize reward under a KL leash to the
reference policy) has a closed-form optimal policy, and inverting it lets the
policy itself define an *implicit* reward r(x,y) = beta * log(pi(y|x)/ref(y|x)).
Plugging that into the Bradley-Terry preference likelihood gives a plain
classification loss over (chosen, rejected) pairs — no reward model, no PPO:

    loss = -log sigmoid( beta * [ (log pi(yw|x) - log ref(yw|x))
                                 - (log pi(yl|x) - log ref(yl|x)) ] )

Input: jsonl of {"prompt": [...messages...], "chosen": str, "rejected": str}
(UltraFeedback converted to this shape).

    python -m training.dpo --config training/configs/dpo.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from model.config import PRESETS
from model.transformer import Transformer
from tokenizer.bpe import BPETokenizer
from training.checkpoint import load_checkpoint, save_checkpoint
from training.optim import build_optimizer, lr_at, set_lr
from training.templating import render_chat


def dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (loss, chosen_rewards, rejected_rewards); rewards are the
    implicit per-example rewards beta * log(pi/ref), useful for margin logs."""
    pi_logratios = policy_chosen_logp - policy_rejected_logp
    ref_logratios = ref_chosen_logp - ref_rejected_logp
    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits).mean()
    chosen_rewards = beta * (policy_chosen_logp - ref_chosen_logp).detach()
    rejected_rewards = beta * (policy_rejected_logp - ref_rejected_logp).detach()
    return loss, chosen_rewards, rejected_rewards


def sequence_logprob(
    model: Transformer, ids: torch.Tensor, prompt_len: int
) -> torch.Tensor:
    """Sum of token log-probs of the response part of `ids` (1, T)."""
    logits, _ = model(ids[:, :-1])
    logp = torch.log_softmax(logits.float(), dim=-1)
    tgt = ids[:, 1:]
    tok_logp = torch.gather(logp, 2, tgt.unsqueeze(-1)).squeeze(-1)  # (1, T-1)
    return tok_logp[:, prompt_len - 1 :].sum(dim=-1)  # response starts at prompt_len


def encode_pair(tok: BPETokenizer, prompt_msgs: list[dict], response: str, max_len: int):
    prompt_text = render_chat(prompt_msgs, add_generation_prompt=True)
    prompt_ids = tok.encode(prompt_text)
    resp_ids = tok.encode_ordinary(response) + [tok.special_tokens["<|im_end|>"]]
    ids = (prompt_ids + resp_ids)[:max_len]
    return torch.tensor([ids], dtype=torch.long), min(len(prompt_ids), max_len - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.get("seed", 1337))
    tok = BPETokenizer.load(cfg["tokenizer"])
    beta = cfg.get("beta", 0.1)

    mc = PRESETS[cfg["model"]]
    policy = Transformer(mc).to(device)
    load_checkpoint(cfg["init_from"], policy, restore_rng=False, map_location=device)
    ref = Transformer(mc).to(device)
    load_checkpoint(cfg["init_from"], ref, restore_rng=False, map_location=device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    pairs = []
    with open(cfg["data"], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))

    optimizer = build_optimizer(policy, lr=cfg["lr"], weight_decay=0.0)
    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    )
    accum = cfg.get("grad_accum", 8)
    epochs = cfg.get("epochs", 1)
    total_steps = len(pairs) * epochs // accum

    policy.train()
    step = micro = 0
    stats = {"loss": 0.0, "margin": 0.0, "acc": 0.0, "kl": 0.0}
    t0 = time.time()
    for epoch in range(epochs):
        for pair in pairs:
            c_ids, c_plen = encode_pair(tok, pair["prompt"], pair["chosen"], mc.max_seq_len)
            r_ids, r_plen = encode_pair(tok, pair["prompt"], pair["rejected"], mc.max_seq_len)
            c_ids, r_ids = c_ids.to(device), r_ids.to(device)

            with autocast_ctx:
                pc = sequence_logprob(policy, c_ids, c_plen)
                pr = sequence_logprob(policy, r_ids, r_plen)
                with torch.no_grad():
                    rc = sequence_logprob(ref, c_ids, c_plen)
                    rr = sequence_logprob(ref, r_ids, r_plen)
                loss, cw, rw = dpo_loss(pc, pr, rc, rr, beta)
            (loss / accum).backward()

            stats["loss"] += loss.item() / accum
            stats["margin"] += (cw - rw).mean().item() / accum
            stats["acc"] += float((cw > rw).float().mean()) / accum
            # implicit forward KL estimate on chosen sequences: E[log pi - log ref]
            stats["kl"] += (pc - rc).mean().item() / accum

            micro += 1
            if micro % accum == 0:
                set_lr(optimizer, lr_at(step, cfg["lr"], cfg.get("warmup_steps", 50), total_steps))
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.get("grad_clip", 1.0))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.get("log_every", 10) == 0:
                    print(f"step {step}/{total_steps} | loss {stats['loss'] / step:.4f} "
                          f"| reward margin {stats['margin'] / step:+.3f} "
                          f"| pref acc {stats['acc'] / step:.2%} "
                          f"| KL(pi||ref) {stats['kl'] / step:+.3f} | {time.time() - t0:.0f}s")

    out = Path(cfg["out_dir"]) / "dpo_final.pt"
    save_checkpoint(out, step, policy, optimizer, extra={"config": cfg})
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
