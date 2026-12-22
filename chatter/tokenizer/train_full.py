from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from chatter.tokenizer.bpe import PRETOKEN_PATTERN

VOCAB_SIZE = 128 * 256  # 32,768

CORE_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|meta|>",
    "<|chat|>",
    "<|msg|>",
    "<|end|>",
    "<|pause|>",
    "<|think|>",
    "</|think|>",
    "<|tool_call|>",
    "</|tool_call|>",
    "<|tool_result|>",
    "</|tool_result|>",
]

RESERVED_SPECIAL_TOKENS = [f"<|reserved_{i}|>" for i in range(64 - len(CORE_SPECIAL_TOKENS))]

SPECIAL_TOKENS = CORE_SPECIAL_TOKENS + RESERVED_SPECIAL_TOKENS


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKEN_PATTERN.pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def train_and_save(files: list[Path], out_path: Path, vocab_size: int = VOCAB_SIZE) -> Tokenizer:
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train(files=[str(p) for p in files], trainer=trainer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


if __name__ == "__main__":
    twitch = Path("data/tokenizer/twitch_train.txt")
    web = Path("data/tokenizer/web_train.txt")
    files = [twitch, twitch, web]

    tok_32k = train_and_save(files, Path("artifacts/chatter_bpe_32k.json"), vocab_size=VOCAB_SIZE)
    assert tok_32k.get_vocab_size() == VOCAB_SIZE
