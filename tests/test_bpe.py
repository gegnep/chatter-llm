from chatter.tokenizer.bpe import PRETOKEN_PATTERN, ByteBPE, get_pair_counts, merge_pair


def test_helpers():
    assert get_pair_counts([1, 2, 1, 2, 3]) == {(1, 2): 2, (2, 1): 1, (2, 3): 1}
    assert merge_pair([1, 1, 1], (1, 1), 256) == [256, 1]
    assert PRETOKEN_PATTERN.findall("5Head 4Weird u1: 123456") == [
        "5Head",
        " 4Weird",
        " u1",
        ":",
        " 123",
        "456",
    ]


def test_no_cross_word_merges():
    tok = ByteBPE()
    tok.train("KEKW KEKW KEKW Sadge! Sadge? KEK LULW", vocab_size=264)
    assert b"KEKW KEKW " not in tok.vocab.values()


def test_roundtrip_and_compression():
    tok = ByteBPE()
    tok.train("KEKW KEKW KEKW Sadge! Sadge? KEK LULW", vocab_size=264)
    sample = "KEKW KEKW KEKW Sadge! Sadge? KEK LULW"
    encoded = tok.encode(sample)
    assert len(encoded) < len(sample.encode("utf-8"))
    assert tok.decode(encoded) == sample
    sample = "KEKW Sadge LULW 💀"
    encoded = tok.encode(sample)
    assert len(encoded) < len(sample.encode("utf-8"))
    assert tok.decode(encoded) == sample
    sample = ""
    encoded = tok.encode(sample)
    assert encoded == []
    assert tok.decode(encoded) == sample


def test_special_tokens():
    tok = ByteBPE()
    tok.register_special_tokens(["<|meta|>", "<|chat|>", "<|msg|>", "<|end|>", "<|pause|>"])
    sample = "<|msg|> u1: KEKW <|end|><|pause|><|msg|> u2: Sadge <|end|>"
    encoded = tok.encode(sample)
    assert tok.special_tokens["<|msg|>"] in encoded
    assert tok.special_tokens["<|pause|>"] in encoded
    assert tok.decode(encoded) == sample


def test_save_and_load(tmp_path):
    path = tmp_path / "bpe.json"
    tok = ByteBPE()
    sample = "KEKW KEKW KEKW Sadge! Sadge? KEK LULW"
    tok.train(sample, vocab_size=264)
    tok.register_special_tokens(["<|meta|>", "<|chat|>", "<|msg|>", "<|end|>", "<|pause|>"])
    sample = "<|msg|> u1: KEKW <|end|><|pause|><|msg|> u2: Sadge <|end|>"
    tok.save(path)
    reload = ByteBPE.load(path)
    assert reload.encode(sample) == tok.encode(sample)
    assert reload.decode(reload.encode(sample)) == sample
