from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from chatter.model import ChatterLM, ModelConfig
from chatter.train.checkpoint import load_checkpoint, save_checkpoint, unwrap_model
from chatter.train.data import MixedShardLoader, ShardStream, write_shard
from chatter.train.optim import build_optimizer


def _make_cfg(**overrides) -> ModelConfig:
    base = ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        vocab_size=256,
        max_seq_len=32,
        sdpa_backend="math",
    )
    return replace(base, **overrides)


def _make_loader(tmp_path: Path, seq_len: int = 8, batch_size: int = 2) -> MixedShardLoader:
    p_a = write_shard(tmp_path / "a.bin", np.arange(0, 200, dtype=np.int64), vocab_size=256)
    p_b = write_shard(tmp_path / "b.bin", np.arange(50, 250, dtype=np.int64), vocab_size=256)
    return MixedShardLoader(
        {
            "a": ShardStream([p_a], seq_len=seq_len, expected_vocab_size=256),
            "b": ShardStream([p_b], seq_len=seq_len, expected_vocab_size=256),
        },
        {"a": 0.6, "b": 0.4},
        batch_size=batch_size,
        seed=42,
    )


class _DummyDDP(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.module = inner


class _DummyCompile(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self._orig_mod = inner


def test_unwrap_and_clean_keys(tmp_path: Path) -> None:
    cfg = _make_cfg()
    raw = ChatterLM(cfg)
    wrapped = _DummyCompile(_DummyDDP(raw))
    opt = build_optimizer(raw, lr=1e-3)

    assert unwrap_model(wrapped) is raw

    saved_ckpt = save_checkpoint(
        out_dir=tmp_path, step=0, tokens_seen=0, model=wrapped, optimizer=opt
    )
    assert saved_ckpt is not None
    loaded_ckpt = torch.load(saved_ckpt, map_location="cpu", weights_only=False)
    assert not any(k.startswith(("module.", "_orig_mod.")) for k in loaded_ckpt["model"])
    assert set(loaded_ckpt["model"].keys()) == set(raw.state_dict().keys())


def test_exact_resume_equivalence(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _make_cfg()
    model = ChatterLM(cfg)
    opt = build_optimizer(model, lr=1e-3)
    loader = _make_loader(tmp_path)

    def step_once(m: ChatterLM, o: torch.optim.Optimizer, ld: MixedShardLoader) -> float:
        x, y = ld.next_batch()
        o.zero_grad(set_to_none=True)
        _, loss = m(x, targets=y)
        assert loss is not None
        loss.backward()
        o.step()
        return loss.item()

    for _ in range(5):
        _ = step_once(m=model, o=opt, ld=loader)
    ckpt_step_5 = save_checkpoint(
        out_dir=tmp_path, step=5, tokens_seen=80, model=model, optimizer=opt, loader=loader
    )
    assert ckpt_step_5 is not None

    ref_losses = []
    for _ in range(5):
        loss = step_once(m=model, o=opt, ld=loader)
        ref_losses.append(loss)

    model2 = ChatterLM(cfg)
    opt2 = build_optimizer(model2, lr=1e-3)
    loader2 = _make_loader(tmp_path)
    load_ckpt2 = load_checkpoint(path=ckpt_step_5, model=model2, optimizer=opt2, loader=loader2)

    assert load_ckpt2.step == 5
    assert load_ckpt2.tokens_seen == 80

    ref_losses2 = []
    for _ in range(5):
        loss = step_once(m=model2, o=opt2, ld=loader2)
        ref_losses2.append(loss)

    assert ref_losses2 == pytest.approx(ref_losses)
    for p1, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        torch.testing.assert_close(p1, p2)


def test_branch_mode_rolling_cleanup_and_guards(tmp_path: Path) -> None:
    cfg = _make_cfg()
    model = ChatterLM(cfg)
    opt = build_optimizer(model, lr=1e-3)
    loader = _make_loader(tmp_path)
    ckpt_dir = tmp_path / "ckpts"

    assert (
        save_checkpoint(ckpt_dir, step=1, tokens_seen=16, model=model, optimizer=opt, rank=1)
        is None
    )
    assert not ckpt_dir.exists()

    with pytest.raises(ValueError):
        save_checkpoint(ckpt_dir, step=-1, tokens_seen=16, model=model, optimizer=opt)
    with pytest.raises(ValueError):
        save_checkpoint(ckpt_dir, step=1, tokens_seen=-1, model=model, optimizer=opt)
    with pytest.raises(ValueError):
        save_checkpoint(ckpt_dir, step=1, tokens_seen=16, keep_last=-1, model=model, optimizer=opt)

    for s in range(1, 5):
        save_checkpoint(
            ckpt_dir, step=s, tokens_seen=s * 16, model=model, optimizer=opt, keep_last=2
        )
    branch_path = save_checkpoint(
        ckpt_dir,
        step=4,
        tokens_seen=64,
        model=model,
        optimizer=opt,
        loader=None,
        keep_last=2,
        filename="phase1_branch.pt",
    )
    assert branch_path is not None
    assert sorted(p.name for p in ckpt_dir.iterdir()) == [
        "phase1_branch.pt",
        "step_00000003.pt",
        "step_00000004.pt",
    ]

    with pytest.raises(ValueError):
        load_checkpoint(branch_path, model=model, optimizer=opt, loader=loader)

    loader.next_batch()
    loader.next_batch()
    before = loader.state_dict()
    meta = load_checkpoint(branch_path, model=model, optimizer=opt, loader=None, restore_rng=False)
    assert meta.step == 4
    assert meta.tokens_seen == 64
    assert loader.state_dict() == before
