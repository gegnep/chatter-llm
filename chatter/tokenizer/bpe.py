import re

PRETOKEN_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def get_pair_counts(
    ids: list[int],
    counts: dict[tuple[int, int], int] | None = None,
) -> dict[tuple[int, int], int]:
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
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

    def train(self, text: str, vocab_size: int) -> None:
        assert vocab_size >= 256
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
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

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

    def encode(self, text: str) -> list[int]:
        chunks = PRETOKEN_PATTERN.findall(text)
        out: list[int] = []
        for c in chunks:
            out.extend(self._encode_chunk(c.encode("utf-8")))
        return out


if __name__ == "__main__":
    print(get_pair_counts([10, 20, 10, 20, 30]))
    print(merge_pair([10, 20, 10, 20, 30], (10, 20), 256))
    print(merge_pair([1, 1, 1], (1, 1), 256))

    tok = ByteBPE()
    tok.train("KEKW KEKW KEKW Sadge! Sadge? KEK LULW", vocab_size=264)
    for idx in range(256, len(tok.vocab)):
        print(idx, tok.vocab[idx])
    print("decoded:", tok.decode([259]))
    sample = "KEKW Sadge LULW 💀"
    encoded = tok.encode(sample)
    print(
        "encoded:",
        encoded,
        f"({len(sample.encode('utf-8'))} bytes -> {len(encoded)} tokens)",
    )
    assert tok.decode(encoded) == sample
    print("round trip good")
