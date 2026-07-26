"""Speculative decoding (Leviathan et al. 2023), draft + target.

The draft model (10-30M) proposes k tokens autoregressively; the target
verifies all k in ONE forward pass. Rejection sampling keeps the output
distribution exactly the target's:

  for each proposed token x with draft prob q(x) and target prob p(x):
      accept with prob min(1, p(x)/q(x))
      on reject: resample from norm(max(0, p - q)) and stop.
  if all k accepted: sample one bonus token from the target's k+1-th logits.

Decode is memory-bandwidth-bound (each step reads all weights for one token),
so k accepted tokens per target read ≈ k× speedup, discounted by acceptance
rate and draft cost. We report both.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from model.transformer import KVCache, Transformer


@dataclass
class SpecStats:
    proposed: int = 0
    accepted: int = 0
    target_forwards: int = 0
    tokens_out: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / max(self.proposed, 1)

    @property
    def tokens_per_target_forward(self) -> float:
        return self.tokens_out / max(self.target_forwards, 1)


def _probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0.0:
        p = torch.zeros_like(logits)
        p.scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        return p
    return F.softmax(logits / temperature, dim=-1)


@torch.inference_mode()
def speculative_generate(
    target: Transformer,
    draft: Transformer,
    prompt_ids: list[int],
    max_new_tokens: int,
    k: int = 4,
    temperature: float = 0.0,
    seed: int = 0,
) -> tuple[list[int], SpecStats]:
    """Generate with draft-assisted decoding. Returns (output ids, stats).
    With temperature=0 this is provably identical to greedy target decoding
    (the parity test asserts it)."""
    device = next(target.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    stats = SpecStats()

    ids = torch.tensor([prompt_ids], device=device)
    out: list[int] = []
    # Sequence state is replayed each round through fresh prefill on the
    # accepted prefix. Contiguous caches with rollback would be the
    # production version; recompute keeps the algorithm auditable and the
    # acceptance-rate numbers identical.
    while len(out) < max_new_tokens:
        ctx = torch.tensor([prompt_ids + out], device=device)
        if ctx.shape[1] + k + 1 > target.cfg.max_seq_len:
            break

        # 1) draft proposes k tokens with probs q_i
        d_ids = ctx.clone()
        qs = []
        proposal = []
        for _ in range(k):
            logits, _ = draft(d_ids)
            q = _probs(logits[:, -1].float(), temperature)
            tok = (q.argmax(-1) if temperature == 0.0
                   else torch.multinomial(q.cpu(), 1, generator=gen).to(device).squeeze(-1))
            qs.append(q[0])
            proposal.append(int(tok))
            d_ids = torch.cat([d_ids, tok.view(1, 1)], dim=1)
        stats.proposed += k

        # 2) one target forward over context + proposal
        t_in = torch.cat([ctx, torch.tensor([proposal], device=device)], dim=1)
        t_logits, _ = target(t_in)
        stats.target_forwards += 1
        # p_i = target dist at the position predicting proposal[i]
        base = ctx.shape[1] - 1
        ps = [_probs(t_logits[0, base + i].float(), temperature) for i in range(k + 1)]

        # 3) accept/reject
        n_accept = 0
        for i, tok in enumerate(proposal):
            p_tok, q_tok = float(ps[i][tok]), float(qs[i][tok])
            u = float(torch.rand(1, generator=gen))
            if q_tok > 0 and u <= min(1.0, p_tok / max(q_tok, 1e-20)):
                out.append(tok)
                n_accept += 1
                if len(out) >= max_new_tokens:
                    break
            else:
                residual = torch.clamp(ps[i] - qs[i], min=0.0)
                if residual.sum() <= 0:
                    residual = ps[i]
                # normalize on the residual's own device, then move to CPU for
                # multinomial (the generator lives on CPU) — dividing a .cpu()
                # tensor by a CUDA-resident sum would mismatch devices.
                tok2 = int(torch.multinomial((residual / residual.sum()).cpu(), 1, generator=gen))
                out.append(tok2)
                break
        else:
            # all k accepted: bonus token from the target's last position
            if len(out) < max_new_tokens:
                bonus = (int(ps[k].argmax()) if temperature == 0.0
                         else int(torch.multinomial(ps[k].cpu(), 1, generator=gen)))
                out.append(bonus)
        stats.accepted += n_accept
        stats.tokens_out = len(out)

    return out, stats
