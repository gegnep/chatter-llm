from pathlib import Path

import numpy as np
import pytest
import torch

from chatter.train.data import (
    SHARD_MAGIC,
    SHARD_VERSION,
    MixedShardLoader,
    ShardStream,
    open_shard,
    read_shard_header,
    write_shard,
)


def test_shard_io_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    tokens = np.arange(100, dtype=np.int64)
    write_shard(path, tokens, vocab_size=256)

    header = read_shard_header(path)
    assert header.magic == SHARD_MAGIC
    assert header.version == SHARD_VERSION
    assert header.num_tokens == 100
    assert header.vocab_size == 256

    mm = open_shard(path, expected_vocab_size=256)
    assert np.array_equal(mm, tokens)

    # Invalid write_shard inputs
    with pytest.raises(ValueError):
        write_shard(tmp_path / "bad_2d.bin", np.zeros((2, 4), dtype=np.int64), vocab_size=256)
    with pytest.raises(ValueError):
        write_shard(tmp_path / "empty_array.bin", np.array([], dtype=np.int64), vocab_size=256)
    with pytest.raises(ValueError):
        write_shard(tmp_path / "float_array.bin", np.zeros((4), dtype=np.float32), vocab_size=256)
    with pytest.raises(ValueError):
        write_shard(
            tmp_path / "negative_token.bin", np.array([-1, 0, 1], dtype=np.int64), vocab_size=256
        )
    with pytest.raises(ValueError):
        write_shard(
            tmp_path / "token_eq_vocab.bin", np.array([0, 256], dtype=np.int64), vocab_size=256
        )
    with pytest.raises(ValueError):
        write_shard(
            tmp_path / "large_vocab.bin", np.array([0, 1], dtype=np.int64), vocab_size=70_000
        )

    # Corrupt / mismatched files
    with pytest.raises(ValueError):
        open_shard(path, expected_vocab_size=512)

    short = tmp_path / "short.bin"
    short.write_bytes(b"tiny")
    with pytest.raises(ValueError):
        read_shard_header(short)

    bad_magic = tmp_path / "bad_magic.bin"
    raw = bytearray(path.read_bytes())
    raw[0] ^= 0xFF
    bad_magic.write_bytes(raw)
    with pytest.raises(ValueError):
        read_shard_header(bad_magic)

    bad_vers = tmp_path / "bad_vers.bin"
    raw = bytearray(path.read_bytes())
    raw[4] ^= 1
    bad_vers.write_bytes(raw)
    with pytest.raises(ValueError):
        read_shard_header(bad_vers)

    bad_load = tmp_path / "bad_load.bin"
    raw = bytearray(path.read_bytes())
    bad_load.write_bytes(raw[:-2])
    with pytest.raises(ValueError):
        read_shard_header(bad_load)


def test_shard_stream_alignment_and_guards(tmp_path: Path) -> None:
    p = write_shard(tmp_path / "s.bin", np.arange(50, dtype=np.int64), vocab_size=128)
    stream = ShardStream([p], seq_len=8, expected_vocab_size=128)

    x, y = stream.next_batch(2)
    assert x.shape == (2, 8)
    assert y.shape == (2, 8)
    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert torch.equal(x[0], torch.arange(0, 8))
    assert torch.equal(y[0], torch.arange(1, 9))
    assert torch.equal(x[1], torch.arange(8, 16))
    assert torch.equal(y[1], torch.arange(9, 17))

    with pytest.raises(ValueError):
        s = ShardStream([], seq_len=8)
    with pytest.raises(ValueError):
        s = ShardStream([p], seq_len=0, expected_vocab_size=128)
    with pytest.raises(ValueError):
        s = ShardStream([p], seq_len=8, rank=2, world_size=2, expected_vocab_size=128)
    with pytest.raises(ValueError):
        s = ShardStream([p], seq_len=8, world_size=8, expected_vocab_size=128)


def test_ddp_disjoint_and_epoch_rollover(tmp_path: Path) -> None:
    a = write_shard(tmp_path / "a.bin", np.arange(0, 33, dtype=np.int64), vocab_size=256)
    b = write_shard(tmp_path / "b.bin", np.arange(100, 133, dtype=np.int64), vocab_size=256)

    s0 = ShardStream([a, b], seq_len=8, rank=0, world_size=2, expected_vocab_size=256)
    s1 = ShardStream([a, b], seq_len=8, rank=1, world_size=2, expected_vocab_size=256)

    x0, y0 = s0.next_seq()
    x1, y1 = s1.next_seq()
    assert torch.equal(x0, torch.arange(0, 8))
    assert torch.equal(y0, torch.arange(1, 9))
    assert torch.equal(x1, torch.arange(8, 16))
    assert torch.equal(y1, torch.arange(9, 17))

    x0, y0 = s0.next_seq()
    x1, y1 = s1.next_seq()
    assert torch.equal(x0, torch.arange(16, 24))
    assert torch.equal(y0, torch.arange(17, 25))
    assert torch.equal(x1, torch.arange(24, 32))
    assert torch.equal(y1, torch.arange(25, 33))

    x0, _ = s0.next_seq()
    x1, _ = s1.next_seq()
    assert s0.shard_idx == 1 and s1.shard_idx == 1
    assert s0.epoch == 0 and s1.epoch == 0
    assert torch.equal(x0, torch.arange(100, 108))
    assert torch.equal(x1, torch.arange(108, 116))

    _, _ = s0.next_seq()
    _, _ = s1.next_seq()
    x0, _ = s0.next_seq()
    x1, _ = s1.next_seq()
    assert s0.shard_idx == 0 and s1.shard_idx == 0
    assert s0.epoch == 1 and s1.epoch == 1
    assert torch.equal(x0, torch.arange(0, 8))
    assert torch.equal(x1, torch.arange(8, 16))


def test_mixed_loader_ratios_and_validation(tmp_path: Path) -> None:
    p_edu = write_shard(tmp_path / "edu.bin", np.arange(0, 500, dtype=np.int64), vocab_size=4096)
    p_dclm = write_shard(
        tmp_path / "dclm.bin", np.arange(1000, 1500, dtype=np.int64), vocab_size=4096
    )
    p_tw = write_shard(tmp_path / "tw.bin", np.arange(2000, 2500, dtype=np.int64), vocab_size=4096)

    streams = {
        "edu": ShardStream([p_edu], seq_len=8, expected_vocab_size=4096),
        "dclm": ShardStream([p_dclm], seq_len=8, expected_vocab_size=4096),
        "twitch": ShardStream([p_tw], seq_len=8, expected_vocab_size=4096),
    }
    loader = MixedShardLoader(
        streams, {"edu": 0.5, "dclm": 0.4, "twitch": 0.1}, batch_size=32, seed=42
    )

    counts = {0: 0, 1: 0, 2: 0}
    total = 0
    for _ in range(60):
        x, y = loader.next_batch()
        assert torch.equal(y, x + 1)
        for first_tok in x[:, 0].tolist():
            counts[first_tok // 1000] += 1
        total += x.shape[0]

    assert abs(counts[0] / total - 0.5) < 0.04
    assert abs(counts[1] / total - 0.4) < 0.04
    assert abs(counts[2] / total - 0.1) < 0.04

    with pytest.raises(ValueError):
        loader = MixedShardLoader(streams, {"edu": 0.5, "bogus": 0.5}, batch_size=32, seed=42)
    with pytest.raises(ValueError):
        loader = MixedShardLoader(
            streams, {"edu": 0.0, "dclm": 0.5, "twitch": 0.5}, batch_size=32, seed=42
        )
    with pytest.raises(ValueError):
        loader = MixedShardLoader(
            {
                "edu": ShardStream([p_edu], seq_len=8, expected_vocab_size=4096),
                "dclm": ShardStream([p_dclm], seq_len=4, expected_vocab_size=4096),
            },
            {"edu": 0.5, "dclm": 0.5},
            batch_size=32,
            seed=42,
        )


def test_exact_checkpoint_resume(tmp_path: Path) -> None:
    p_a = write_shard(tmp_path / "a.bin", np.arange(0, 200, dtype=np.int64), vocab_size=4096)
    p_b = write_shard(tmp_path / "b.bin", np.arange(1000, 1200, dtype=np.int64), vocab_size=4096)

    def make_loader() -> MixedShardLoader:
        return MixedShardLoader(
            {
                "a": ShardStream([p_a], seq_len=8, expected_vocab_size=4096),
                "b": ShardStream([p_b], seq_len=8, expected_vocab_size=4096),
            },
            {"a": 0.7, "b": 0.3},
            batch_size=4,
            seed=7,
        )

    loader = make_loader()
    for _ in range(7):
        loader.next_batch()

    state = loader.state_dict()
    ref = [loader.next_batch() for _ in range(5)]

    restored = make_loader()
    restored.load_state_dict(state)
    for ref_x, ref_y in ref:
        got_x, got_y = restored.next_batch()
        assert torch.equal(got_x, ref_x)
        assert torch.equal(got_y, ref_y)
