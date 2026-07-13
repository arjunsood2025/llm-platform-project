"""Chat templating and SFT example construction (ChatML-style).

Rendered form:
    <|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n{content}<|im_end|>\n

Loss masking: labels are -100 (ignored) everywhere except assistant *content*
tokens and the closing <|im_end|> — the model learns to produce answers and to
stop, but is never trained to parrot prompts.
"""
from __future__ import annotations

from dataclasses import dataclass

from tokenizer.bpe import BPETokenizer

IGNORE = -100


def render_chat(messages: list[dict], add_generation_prompt: bool = False) -> str:
    out = []
    for m in messages:
        out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
    return "".join(out)


def build_sft_example(tok: BPETokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Return (input_ids, labels) with prompt tokens masked to -100."""
    ids: list[int] = []
    labels: list[int] = []
    for m in messages:
        header = tok.encode(f"<|im_start|>{m['role']}\n")
        content = tok.encode_ordinary(m["content"])
        footer = tok.encode("<|im_end|>\n")
        ids += header + content + footer
        if m["role"] == "assistant":
            # learn content + <|im_end|>; never learn the header or trailing \n
            labels += [IGNORE] * len(header) + content + footer[:1] + [IGNORE] * (len(footer) - 1)
        else:
            labels += [IGNORE] * (len(header) + len(content) + len(footer))
    return ids, labels


@dataclass
class PackedBatch:
    input_ids: list[list[int]]
    labels: list[list[int]]


def pack_examples(
    examples: list[tuple[list[int], list[int]]], seq_len: int, pad_id: int
) -> PackedBatch:
    """Greedy sequence packing: concatenate examples into seq_len bins so short
    chats don't waste compute on padding. Examples longer than seq_len are
    truncated. Padding gets label -100."""
    rows_ids: list[list[int]] = []
    rows_lab: list[list[int]] = []
    cur_ids: list[int] = []
    cur_lab: list[int] = []
    for ids, lab in examples:
        ids, lab = ids[:seq_len], lab[:seq_len]
        if len(cur_ids) + len(ids) > seq_len:
            rows_ids.append(cur_ids + [pad_id] * (seq_len - len(cur_ids)))
            rows_lab.append(cur_lab + [IGNORE] * (seq_len - len(cur_lab)))
            cur_ids, cur_lab = [], []
        cur_ids += ids
        cur_lab += lab
    if cur_ids:
        rows_ids.append(cur_ids + [pad_id] * (seq_len - len(cur_ids)))
        rows_lab.append(cur_lab + [IGNORE] * (seq_len - len(cur_lab)))
    return PackedBatch(rows_ids, rows_lab)
