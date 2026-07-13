import pytest

from tokenizer.bpe import BPETokenizer, _merge

CORPUS = [
    "the quick brown fox jumps over the lazy dog. " * 20,
    "hello world, hello tokenizer! numbers: 12345 67890. " * 20,
    "def train(model, data):\n    return model.fit(data)\n" * 10,
    "unicode: naïve café — 你好世界 🚀 " * 10,
]


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    t = BPETokenizer()
    t.train(CORPUS, vocab_size=600)
    return t


def test_merge_helper():
    assert _merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert _merge([1, 1, 1], (1, 1), 9) == [9, 1]  # left-to-right, non-overlapping


def test_round_trip(tok):
    for text in CORPUS + ["edge\tcases\r\n", "", "🚀🚀", "a", " leading space"]:
        assert tok.decode(tok.encode(text)) == text


def test_compression(tok):
    text = CORPUS[0]
    ids = tok.encode(text)
    assert len(ids) < len(text.encode("utf-8"))  # merges must actually compress


def test_special_tokens(tok):
    text = "hi<|endoftext|>there"
    ids = tok.encode(text)
    assert tok.eot_id in ids
    assert tok.decode(ids) == text
    # With allow_special=False the literal string is byte-encoded, not the id.
    assert tok.eot_id not in tok.encode(text, allow_special=False)


def test_save_load_round_trip(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = BPETokenizer.load(p)
    for text in CORPUS:
        assert tok2.encode(text) == tok.encode(text)
    assert tok2.special_tokens == tok.special_tokens


def test_vocab_size_accounting(tok):
    # vocab_size is a cap: training stops early once no pair occurs >= 2 times.
    assert 256 + len(tok.special_tokens) < tok.vocab_size <= 600
    assert tok.vocab_size == 256 + len(tok.merges) + len(tok.special_tokens)
