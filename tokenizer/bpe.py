"""Byte-pair encoding tokenizer, written from scratch.

Design (mirrors GPT-2/GPT-4 tokenizers):
  1. Pre-split text into chunks with a regex so merges never cross word/space
     boundaries (this is what keeps BPE from learning garbage like "e th").
  2. Run BPE over the UTF-8 *bytes* of each chunk: base vocabulary is the 256
     byte values, each merge adds one new token id.
  3. Special tokens (<|endoftext|>, chat markers, pad) are appended after all
     merges and are never produced by byte merges.

Training uses an inverted index (pair -> set of words containing it) so each
merge only touches affected words instead of rescanning the corpus: O(unique
words containing pair) per merge instead of O(corpus).
"""
from __future__ import annotations

import heapq
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Sequence

try:  # `regex` supports \p{L}/\p{N} and possessive quantifiers (GPT-4 pattern)
    import regex as _re

    HAS_REGEX = True
except ImportError:  # stdlib fallback: ASCII approximation, still correct BPE
    import re as _re  # type: ignore

    HAS_REGEX = False

# cl100k_base (GPT-4) pre-tokenization pattern.
GPT4_SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)
# ASCII-only approximation usable with the stdlib `re` module (dev machines
# without the `regex` package). Same digit-capping and space-prefix behavior.
FALLBACK_SPLIT_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)

DEFAULT_SPECIAL_TOKENS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>")


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every consecutive occurrence of `pair` in `ids` with `new_id`."""
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _pair_counts(ids: Sequence[int], freq: int = 1) -> Counter:
    c: Counter = Counter()
    for a, b in zip(ids, ids[1:]):
        c[(a, b)] += freq
    return c


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}  # (id, id) -> merged id (also the rank order)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.pattern: str = GPT4_SPLIT_PATTERN if HAS_REGEX else FALLBACK_SPLIT_PATTERN
        self._compiled = _re.compile(self.pattern)
        self._special_re = None
        self._encode_cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ train

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 32768,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        verbose: bool = False,
    ) -> None:
        """Learn BPE merges from an iterable of documents.

        `vocab_size` counts bytes + merges + special tokens, matching how the
        embedding table will be sized.
        """
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges <= 0:
            raise ValueError(f"vocab_size={vocab_size} too small for 256 bytes + specials")

        # Count unique pre-split chunks (word-level training a la GPT-2: the
        # corpus collapses to (chunk -> frequency), which is what makes BPE
        # training tractable in Python).
        chunk_freq: Counter = Counter()
        for text in texts:
            chunk_freq.update(self._compiled.findall(text))

        words: list[list[int]] = [list(chunk.encode("utf-8")) for chunk in chunk_freq]
        freqs: list[int] = list(chunk_freq.values())

        # Global pair counts + inverted index pair -> word indices.
        pair_counts: Counter = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = {}
        for wi, (ids, f) in enumerate(zip(words, freqs)):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += f
                pair_to_words.setdefault(pair, set()).add(wi)

        # Max-heap over candidate pairs (negated counts, since heapq is a
        # min-heap), with lazy deletion: entries go stale as pair_counts
        # changes elsewhere, so a pop is only accepted if its count still
        # matches. This turns merge selection from an O(unique pairs) scan
        # per merge into ~O(log n), which is what makes training tractable
        # on a real corpus instead of just small unit-test inputs. Tie-break
        # (highest count, then lowest (a, b)) is preserved exactly: popping
        # (-count, a, b) from a min-heap yields highest count first, then
        # lowest a, then lowest b, matching the old `max(..., key=...)`.
        heap = [(-c, a, b) for (a, b), c in pair_counts.items()]
        heapq.heapify(heap)

        def push(p: tuple[int, int]) -> None:
            c = pair_counts.get(p)
            if c is not None:
                heapq.heappush(heap, (-c, p[0], p[1]))

        for i in range(n_merges):
            pair = None
            while heap:
                neg_c, a, b = heapq.heappop(heap)
                if pair_counts.get((a, b)) == -neg_c:
                    pair = (a, b)
                    break
            if pair is None or pair_counts[pair] < 2:
                break  # nothing left worth merging
            new_id = 256 + i
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            # Incremental update: only words containing `pair` change.
            for wi in pair_to_words.pop(pair, set()):
                ids, f = words[wi], freqs[wi]
                before = _pair_counts(ids, f)
                merged = _merge(ids, pair, new_id)
                after = _pair_counts(merged, f)
                words[wi] = merged
                for p, c in (before - after).items():
                    pair_counts[p] -= c
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                        pair_to_words.pop(p, None)
                    else:
                        push(p)
                for p, c in (after - before).items():
                    pair_counts[p] += c
                    pair_to_words.setdefault(p, set()).add(wi)
                    push(p)
                # Words that no longer contain p must be dropped lazily; a
                # stale index entry is harmless (before-after diff is zero).
            if verbose and (i + 1) % 1000 == 0:
                print(f"merge {i + 1}/{n_merges}: {pair} -> {new_id} ({self.vocab[new_id]!r})")

        self._register_specials(special_tokens)
        self._encode_cache.clear()

    def _register_specials(self, special_tokens: Sequence[str]) -> None:
        next_id = 256 + len(self.merges)
        self.special_tokens = {tok: next_id + i for i, tok in enumerate(special_tokens)}
        for tok, tid in self.special_tokens.items():
            self.vocab[tid] = tok.encode("utf-8")
        if self.special_tokens:
            escaped = "|".join(_re.escape(t) for t in self.special_tokens)
            self._special_re = _re.compile(f"({escaped})")

    # ----------------------------------------------------------------- encode

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._encode_cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Merge the lowest-rank (earliest-learned) pair first — must match
            # training order exactly or encodings diverge from the learned vocab.
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda p: self.merges.get(p, 1 << 60))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        if len(self._encode_cache) < 1_000_000:
            self._encode_cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as plain text."""
        out: list[int] = []
        for chunk in self._compiled.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode text; occurrences of registered special tokens become their ids."""
        if not allow_special or not self._special_re:
            return self.encode_ordinary(text)
        out: list[int] = []
        for part in self._special_re.split(text):
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def decode(self, ids: Iterable[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------- properties

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def eot_id(self) -> int:
        return self.special_tokens["<|endoftext|>"]

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<|pad|>"]

    # ------------------------------------------------------------ save / load

    def save(self, path: str | Path) -> None:
        payload = {
            "pattern": self.pattern,
            "merges": [[a, b, new] for (a, b), new in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.pattern = payload["pattern"]
        try:
            tok._compiled = _re.compile(tok.pattern)
        except _re.error:  # saved with `regex`-only pattern, loading under `re`
            tok._compiled = _re.compile(FALLBACK_SPLIT_PATTERN)
        for a, b, new in payload["merges"]:
            tok.merges[(a, b)] = new
            tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
        tok._register_specials(list(payload["special_tokens"]))
        # Keep exact ids from file (robust to reordering).
        tok.special_tokens = {k: int(v) for k, v in payload["special_tokens"].items()}
        for t, tid in tok.special_tokens.items():
            tok.vocab[tid] = t.encode("utf-8")
        return tok


def iter_text_files(paths: Sequence[str | Path]) -> Iterator[str]:
    """Yield documents from .txt (whole file) or .jsonl ('text' field) files."""
    for p in map(Path, paths):
        if p.suffix == ".jsonl":
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)["text"]
        else:
            yield p.read_text(encoding="utf-8", errors="replace")
