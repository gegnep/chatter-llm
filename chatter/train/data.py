from pathlib import Path
from dataclasses import dataclass
from collections.abc import Sequence

import copy
import os
import math
import numpy as np
import torch

SHARD_MAGIC = 0x43484154  # ASCII "CHAT"
SHARD_VERSION = 1
HEADER_INTS = 64
HEADER_BYTES = HEADER_INTS * 4
DEFAULT_VOCAB_SIZE = 32_768
HEADER_DTYPE = np.dtype("<u4")
TOKEN_DTYPE = np.dtype("<u2")


@dataclass(frozen=True)
class ShardHeader:
    magic: int
    version: int
    num_tokens: int
    vocab_size: int


def write_shard(path: Path, tokens: np.ndarray, vocab_size: int = DEFAULT_VOCAB_SIZE) -> Path:
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or tokens.size <= 0:
        raise ValueError(f"expected token dim 1 and > 0, got {tokens.ndim}, {tokens.size}")
    if tokens.size > np.iinfo(HEADER_DTYPE).max:
        raise ValueError(f"token size greater than max, {tokens.size} > {np.iinfo(HEADER_DTYPE)}")
    if not 0 < vocab_size <= 65_536:
        raise ValueError(f"expected 0 < vocab_size < 65k, got {vocab_size}")
    if not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError(f"tokens are invalid subtype, got {tokens.dtype}")
    if int(tokens.min()) < 0 or int(tokens.max()) >= vocab_size:
        raise ValueError(
            f"tokens.min() < 0 or tokens.max() >= vocab_size, got {tokens.min()}, {tokens.max()}"
        )

    header = np.zeros(HEADER_INTS, dtype=HEADER_DTYPE)
    header[:4] = [SHARD_MAGIC, SHARD_VERSION, tokens.size, vocab_size]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as f:
            header.tofile(f)
            tokens.astype(TOKEN_DTYPE, copy=False).tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def read_shard_header(path: Path) -> ShardHeader:
    file_size = path.stat().st_size
    if file_size < HEADER_BYTES:
        raise ValueError(f"file_size expected {HEADER_BYTES}, got {file_size}")

    with path.open("rb") as f:
        raw = f.read(HEADER_BYTES)
    h = np.frombuffer(raw, dtype=HEADER_DTYPE)
    magic, version, num_tokens, vocab_size = (int(h[0]), int(h[1]), int(h[2]), int(h[3]))
    if magic != SHARD_MAGIC:
        raise ValueError(f"magic expected {SHARD_MAGIC}, got {magic}")
    if version != SHARD_VERSION:
        raise ValueError(f"version expected {SHARD_VERSION}, got {version}")
    if num_tokens <= 0 or not (0 < vocab_size <= 65_536):
        raise ValueError(f"0 < vocab_size <= 65k num_tokens expected, got {num_tokens}")
    if file_size != HEADER_BYTES + num_tokens * TOKEN_DTYPE.itemsize:
        raise ValueError(
            f"file_size mismatch, expected {HEADER_BYTES + num_tokens * TOKEN_DTYPE.itemsize}, got {file_size}"
        )

    return ShardHeader(magic=magic, version=version, num_tokens=num_tokens, vocab_size=vocab_size)


def open_shard(path: Path, expected_vocab_size: int = DEFAULT_VOCAB_SIZE) -> np.memmap:
    header = read_shard_header(path)
    if header.vocab_size != expected_vocab_size:
        raise ValueError(f"expected vocab_size {expected_vocab_size}, got {header.vocab_size}")
    return np.memmap(
        path, dtype=TOKEN_DTYPE, mode="r", offset=HEADER_BYTES, shape=(header.num_tokens,)
    )


class ShardStream:
    def __init__(
        self,
        shard_paths: Sequence[Path],
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        expected_vocab_size: int = DEFAULT_VOCAB_SIZE,
    ) -> None:
        if len(shard_paths) == 0:
            raise ValueError(f"no shard paths loaded")
        if seq_len <= 0:
            raise ValueError(f"expected seq_len <= 0, got {seq_len}")
        if world_size <= 0:
            raise ValueError(f"expected at least 1 gpu, got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(
                f"expected 0 <= rank < world_size, got rank:{rank}, world_size:{world_size}"
            )

        self.shard_paths = tuple(Path(p) for p in shard_paths)
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.expected_vocab_size = expected_vocab_size
        self.step_tokens = world_size * seq_len

        for p in self.shard_paths:
            header = read_shard_header(p)
            if header.vocab_size != expected_vocab_size:
                raise ValueError(
                    f"header vocab_size {header.vocab_size} != expected_vocab_size {expected_vocab_size}"
                )
            if header.num_tokens < self.step_tokens + 1:
                raise ValueError(
                    f"expected header num_tokens >= {self.step_tokens + 1}, got {header.num_tokens}"
                )

        self.shard_idx = 0
        self.pos = 0
        self.epoch = 0
        self._mmap = open_shard(self.shard_paths[0], self.expected_vocab_size)

    def _load_shard(self, shard_idx: int) -> None:
        self.shard_idx = shard_idx
        self._mmap = open_shard(self.shard_paths[shard_idx], self.expected_vocab_size)

    def next_seq(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pos + self.step_tokens + 1 > len(self._mmap):
            next_idx = (self.shard_idx + 1) % len(self.shard_paths)
            if next_idx == 0:
                self.epoch += 1
            self._load_shard(next_idx)
            self.pos = 0

        start = self.pos + self.rank * self.seq_len
        chunk = self._mmap[start : start + self.seq_len + 1]
        buf = torch.from_numpy(chunk.astype(np.int64))
        x, y = buf[:-1], buf[1:]  # shape: [seq_len]; dtype: torch.long

        self.pos += self.step_tokens
        return x, y

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size <= 0:
            raise ValueError(f"expected batch_size > 0, got {batch_size}")

        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for _ in range(batch_size):
            x, y = self.next_seq()
            xs.append(x)
            ys.append(y)
        return (torch.stack(xs), torch.stack(ys))  # [B, T]; torch.long

    def state_dict(self) -> dict[str, int]:
        return {"shard_idx": self.shard_idx, "pos": self.pos, "epoch": self.epoch}

    def load_state_dict(self, state: dict[str, int]) -> None:
        if not 0 <= state["shard_idx"] < len(self.shard_paths):
            raise ValueError(
                f" expected 0 <= state[shard_idx] < len(self.shard_paths), got 0 <= {state['shard_idx']} < {len(self.shard_paths)}"
            )

        if (
            not 0
            <= state["pos"]
            <= read_shard_header(self.shard_paths[state["shard_idx"]]).num_tokens
        ):
            raise ValueError(
                f"expected 0 <= shard_idx <= read_shard_header(self.shard_paths[shard_idx]).num_tokens, got 0 <= {state['pos']} <= {read_shard_header(self.shard_paths[state['shard_idx']]).num_tokens}"
            )
        if state["epoch"] < 0:
            raise ValueError(f"expected epoch >= 0, got {state['epoch']}")

        self._load_shard(state["shard_idx"])
        self.pos = state["pos"]
        self.epoch = state["epoch"]


class MixedShardLoader:
    def __init__(
        self,
        streams: dict[str, ShardStream],
        weights: dict[str, float],
        batch_size: int,
        seed: int = 0,
    ) -> None:
        if len(streams) == 0:
            raise ValueError(f"expected non-empty streams")
        if batch_size <= 0:
            raise ValueError(f"expected non-negative batch size, got {batch_size}")
        if not set(weights.keys()) == set(streams.keys()):
            raise ValueError(f"keys for weights and streams dont match")
        for w in weights.values():
            if not (math.isfinite(w) and w > 0):
                raise ValueError(f"weight {w} should be finite and > 0")
        seq_lens = {k: s.seq_len for k, s in streams.items()}
        if len(set(seq_lens.values())) != 1:
            raise ValueError(f"len>set>seq_lens should = 1, got {len(set(seq_lens.values()))}")

        self.names = tuple(sorted(streams.keys()))
        self.streams = {name: streams[name] for name in self.names}

        raw_w = np.array([weights[name] for name in self.names], dtype=np.float64)
        self.probs = raw_w / raw_w.sum()

        self.batch_size = batch_size
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        indices = self.rng.choice(len(self.names), size=self.batch_size, p=self.probs)
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for idx in indices:
            x, y = self.streams[self.names[int(idx)]].next_seq()
            xs.append(x)
            ys.append(y)
        return (torch.stack(xs), torch.stack(ys))  # [B, T]; torch.long

    def state_dict(self) -> dict[str, object]:
        return {
            "streams": {name: self.streams[name].state_dict() for name in self.names},
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if not set(state["streams"].keys()) == set(self.names):
            raise ValueError(f"stream keys and names dont match! got {state['streams']}")

        for name in self.names:
            self.streams[name].load_state_dict(state["streams"][name])
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
