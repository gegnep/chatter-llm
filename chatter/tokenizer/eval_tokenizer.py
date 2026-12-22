import re
from pathlib import Path

from tokenizers import Tokenizer

EMOTES = [
    " KEKW",
    " Sadge",
    " OMEGALUL",
    " 5Head",
    " 4Weird",
    " 3Head",
    " POGGIES",
    " Madge",
    " Aware",
    " ICANT",
    " xdd",
    " monkaS",
    " DinkDonk",
    " LULW",
    " CatJAM",
    " Clueless",
    " PauseChamp",
    " PogChamp",
    " peepoSad",
    " copium",
    " PackWatch",
    " BASED",
    " KEK",
    " EZ",
    " 7TV",
]


def bytes_per_token(tok: Tokenizer, text: str) -> float:
    n_bytes = len(text.encode("utf-8"))
    n_tokens = len(tok.encode(text).ids)
    return n_bytes / n_tokens


def emote_stats(tok: Tokenizer) -> tuple[float, int, list[tuple[str, list[str]]]]:
    total_tokens = 0
    one_token = 0
    splits: list[tuple[str, list[str]]] = []

    for emote in EMOTES:
        enc = tok.encode(emote)
        n = len(enc.ids)
        total_tokens += n
        if n == 1:
            one_token += 1
        else:
            splits.append((emote.strip(), enc.tokens))

    return total_tokens / len(EMOTES), one_token, splits


def main() -> None:
    twitch_eval = Path("data/tokenizer/twitch_eval.txt").read_text(encoding="utf-8")
    raw_twitch = re.sub(r"<\|[^|]+\|>\s*", "", twitch_eval)
    web_eval = Path("data/tokenizer/web_eval.txt").read_text(encoding="utf-8")

    models = {
        "chatter-32k": Tokenizer.from_file("artifacts/chatter_bpe_32k.json"),
        "gpt2-50k": Tokenizer.from_pretrained("gpt2"),
        "qwen3-151k": Tokenizer.from_pretrained("Qwen/Qwen3-0.6B"),
    }

    print(
        f"{'Tokenizer':15s} | {'Vocab':>7s} | {'Twitch B/tok':>12s} | {'Raw Twitch B/tok'} | {'Web B/tok':>9s} | {'Emote fert':>10s} | {'1-tok emotes':>12s}"
    )
    print("-" * 99)
    for name, tok in models.items():
        tw_bpt = bytes_per_token(tok, twitch_eval)
        rtw_bpt = bytes_per_token(tok, raw_twitch)
        web_bpt = bytes_per_token(tok, web_eval)
        fert, ones, splits = emote_stats(tok)
        print(
            f"{name:15s} | {tok.get_vocab_size():7d} | {tw_bpt:12.2f} | {rtw_bpt:16.2f} | {web_bpt:9.2f} | {fert:10.2f} | {ones:2d} / {len(EMOTES)}"
        )
        if name == "chatter-32k" and splits:
            print("  chatter-32k split emotes:", splits[:8])


if __name__ == "__main__":
    main()
