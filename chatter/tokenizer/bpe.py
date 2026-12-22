import itertools
import json
import re
from pathlib import Path

PRETOKEN_PATTERN = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[0-9]?[A-Za-z]+[0-9]{0,2}| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def get_pair_counts(
    ids: list[int],
    counts: dict[tuple[int, int], int] | None = None,
) -> dict[tuple[int, int], int]:
    counts = {} if counts is None else counts
    for pair in itertools.pairwise(ids):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPE:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}

    def train(self, text: str, vocab_size: int) -> None:
        assert vocab_size >= 256
        assert not self.special_tokens, "register special tokens after train()"
        chunks = PRETOKEN_PATTERN.findall(text)
        chunk_ids = [list(c.encode("utf-8")) for c in chunks]
        num_merges = vocab_size - 256

        for step in range(num_merges):
            counts: dict[tuple[int, int], int] = {}
            for ids in chunk_ids:
                get_pair_counts(ids, counts)
            if not counts:
                break
            best_pair = max(counts, key=counts.get)
            new_id = 256 + step
            chunk_ids = [merge_pair(ids, best_pair, new_id) for ids in chunk_ids]
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def decode(self, ids: list[int]) -> str:
        parts: list[bytes] = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in self.inverse_special_tokens:
                parts.append(self.inverse_special_tokens[i].encode("utf-8"))
            else:
                raise ValueError(f"unknown token id: {i}")
        return b"".join(parts).decode("utf-8", errors="replace")

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            counts = get_pair_counts(ids)
            best_pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            new_id = self.merges[best_pair]
            ids = merge_pair(ids, best_pair, new_id)
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        chunks = PRETOKEN_PATTERN.findall(text)
        out: list[int] = []
        for c in chunks:
            out.extend(self._encode_chunk(c.encode("utf-8")))
        return out

    def encode(self, text: str) -> list[int]:
        if not self.special_tokens:
            return self._encode_ordinary(text)

        pattern = "(" + "|".join(re.escape(s) for s in self.special_tokens) + ")"
        out: list[int] = []
        for part in re.split(pattern, text):
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self._encode_ordinary(part))
        return out

    def register_special_tokens(self, tokens: list[str]) -> None:
        next_id = len(self.vocab) + len(self.special_tokens)
        for tok in tokens:
            self.special_tokens[tok] = next_id
            self.inverse_special_tokens[next_id] = tok
            next_id += 1

    def save(self, path: str | Path) -> None:
        merges_list = [
            [a, b, new_id] for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1])
        ]
        payload = {
            "merges": merges_list,
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPE":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        for a, b, new_id in data["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        for text, idx in data["special_tokens"].items():
            tok.special_tokens[text] = idx
            tok.inverse_special_tokens[idx] = text
        return tok
