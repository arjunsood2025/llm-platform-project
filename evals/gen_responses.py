"""Generate model completions for a prompt set, for the LLM-judge win-rate.

Reads a prompts jsonl ({"text": ...}), renders each as a ChatML user turn with a
generation prompt, greedy-decodes the assistant response (deterministic, so the
comparison is reproducible), and writes a responses jsonl ({"text": <response>})
aligned line-for-line with the prompts — exactly the format evals/judge.py expects
for --responses-a / --responses-b.

    python -m evals.gen_responses --checkpoint checkpoints/125m_sft/sft_final.pt \
        --model 125m --tokenizer tokenizer/tok32k.json \
        --prompts evals/configs/judge_prompts.jsonl --out out_sft.jsonl
"""
from __future__ import annotations

import argparse
import json

import torch

from model.config import PRESETS
from model.transformer import Transformer
from tokenizer.bpe import BPETokenizer
from training.checkpoint import load_checkpoint
from training.templating import render_chat


@torch.inference_mode()
def generate_all(model: Transformer, tok: BPETokenizer, prompts: list[str],
                 max_new: int, temperature: float) -> list[str]:
    device = next(model.parameters()).device
    eos = tok.special_tokens["<|im_end|>"]
    out: list[str] = []
    for i, p in enumerate(prompts):
        text = render_chat([{"role": "user", "content": p}], add_generation_prompt=True)
        ids = torch.tensor([tok.encode(text)], device=device)
        gen = model.generate(ids, max_new_tokens=max_new, temperature=temperature,
                             eos_id=eos)
        resp = tok.decode(gen[0, ids.shape[1]:].tolist())
        resp = resp.replace("<|im_end|>", "").strip()
        out.append(resp)
        print(f"[{i + 1}/{len(prompts)}] {p[:48]!r} -> {len(resp)} chars")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", default="125m")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompts", required=True, help="jsonl with 'text'")
    ap.add_argument("--out", required=True, help="responses jsonl with 'text'")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0.0 = greedy (deterministic, reproducible comparison)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Transformer(PRESETS[args.model]).to(device).eval()
    load_checkpoint(args.checkpoint, model, restore_rng=False, map_location=device)
    tok = BPETokenizer.load(args.tokenizer)

    with open(args.prompts, encoding="utf-8") as f:
        prompts = [json.loads(l)["text"] for l in f if l.strip()]

    responses = generate_all(model, tok, prompts, args.max_new, args.temperature)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in responses:
            f.write(json.dumps({"text": r}) + "\n")
    print(f"wrote {len(responses)} responses -> {args.out}")


if __name__ == "__main__":
    main()
