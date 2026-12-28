import contextlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from chatter.model import ChatterLM, ModelConfig
from chatter.train.checkpoint import load_checkpoint
from chatter.train.data import MixedShardLoader, ShardStream, write_shard
from chatter.train.optim import WSDSchedule, build_optimizer
from chatter.train.trainer import (
    TrainConfig,
    evaluate_stream,
    run_training,
    train_step,
)


def _make_cfg(**overrides) -> ModelConfig:
    base = ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        vocab_size=64,
        max_seq_len=16,
        sdpa_backend="math",
    )
    return replace(base, **overrides)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grad_accum": 0},
        {"max_steps": 0},
        {"max_grad_norm": 0.0},
        {"log_every": 0},
        {"eval_every": -1},
        {"eval_every": 10, "eval_batches": 0},
        {"ckpt_every": -1},
        {"keep_last": -1},
        {"peak_tflops": 0.0},
    ],
)
def test_train_config_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TrainConfig(**kwargs)


def test_grad_accum_equivalence(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _make_cfg()
    shard = write_shard(
        tmp_path / "s.bin",
        np.arange(0, 500, dtype=np.int64) % cfg.vocab_size,
        vocab_size=cfg.vocab_size,
    )

    m_big = ChatterLM(cfg)
    m_acc = ChatterLM(cfg)
    m_acc.load_state_dict(m_big.state_dict())

    opt_big = build_optimizer(m_big, lr=1e-3)
    opt_acc = build_optimizer(m_acc, lr=1e-3)

    # Single-domain loaders so batch_size=8 x 1 and batch_size=2 x 4 pull the exact same 8 seqs
    ld_big = MixedShardLoader(
        {"a": ShardStream([shard], seq_len=8, expected_vocab_size=cfg.vocab_size)},
        {"a": 1.0},
        batch_size=8,
        seed=0,
    )
    ld_acc = MixedShardLoader(
        {"a": ShardStream([shard], seq_len=8, expected_vocab_size=cfg.vocab_size)},
        {"a": 1.0},
        batch_size=2,
        seed=0,
    )

    cpu = torch.device("cpu")
    loss_big, gn_big = train_step(
        m_big,
        m_big,
        None,
        opt_big,
        ld_big,
        grad_accum=1,
        max_grad_norm=1.0,
        device=cpu,
        use_amp=False,
    )
    loss_acc, gn_acc = train_step(
        m_acc,
        m_acc,
        None,
        opt_acc,
        ld_acc,
        grad_accum=4,
        max_grad_norm=1.0,
        device=cpu,
        use_amp=False,
    )

    assert loss_acc == pytest.approx(loss_big, rel=1e-5, abs=1e-5)
    assert gn_acc == pytest.approx(gn_big, rel=1e-4, abs=1e-4)
    for p1, p2 in zip(m_big.parameters(), m_acc.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, rtol=1e-4, atol=1e-5)


def test_no_sync_count_and_grad_clip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _make_cfg()
    shard = write_shard(
        tmp_path / "s.bin",
        np.arange(0, 500, dtype=np.int64) % cfg.vocab_size,
        vocab_size=cfg.vocab_size,
    )

    class _DummyDDP:
        def __init__(self) -> None:
            self.no_sync_calls = 0

        @contextlib.contextmanager
        def no_sync(self):
            self.no_sync_calls += 1
            yield

    model = ChatterLM(cfg)
    opt = build_optimizer(model, lr=1e-3)
    ddp = _DummyDDP()
    loader = MixedShardLoader(
        {"a": ShardStream([shard], seq_len=8, expected_vocab_size=cfg.vocab_size)},
        {"a": 1.0},
        batch_size=2,
        seed=0,
    )

    _, gn = train_step(
        model,
        model,
        ddp,
        opt,
        loader,
        grad_accum=4,
        max_grad_norm=0.05,
        device=torch.device("cpu"),
        use_amp=False,
    )
    assert ddp.no_sync_calls == 3
    assert gn > 0.05

    post_norm = (
        sum(p.grad.pow(2).sum().item() for p in model.parameters() if p.grad is not None) ** 0.5
    )
    assert post_norm == pytest.approx(0.05, rel=1e-4)


def test_evaluate_stream_deterministic(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _make_cfg()
    shard = write_shard(
        tmp_path / "val.bin",
        np.arange(0, 500, dtype=np.int64) % cfg.vocab_size,
        vocab_size=cfg.vocab_size,
    )
    model = ChatterLM(cfg)
    model.train(True)
    stream = ShardStream([shard], seq_len=8, expected_vocab_size=cfg.vocab_size)

    l1 = evaluate_stream(
        model, stream, batch_size=2, num_batches=3, device=torch.device("cpu"), use_amp=False
    )
    l2 = evaluate_stream(model, stream, batch_size=2, num_batches=3, device=torch.device("cpu"))
    assert l1 == pytest.approx(l2)
    assert model.training is True


def test_run_training_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _make_cfg()
    p_a = write_shard(
        tmp_path / "a.bin",
        np.arange(0, 600, dtype=np.int64) % cfg.vocab_size,
        vocab_size=cfg.vocab_size,
    )
    p_b = write_shard(
        tmp_path / "b.bin",
        np.arange(10, 610, dtype=np.int64) % cfg.vocab_size,
        vocab_size=cfg.vocab_size,
    )

    def make_loader() -> MixedShardLoader:
        return MixedShardLoader(
            {
                "a": ShardStream([p_a], seq_len=8, expected_vocab_size=cfg.vocab_size),
                "b": ShardStream([p_b], seq_len=8, expected_vocab_size=cfg.vocab_size),
            },
            {"a": 0.6, "b": 0.4},
            batch_size=2,
            seed=7,
        )

    def make_vals() -> dict[str, ShardStream]:
        return {
            "a": ShardStream([p_a], seq_len=8, expected_vocab_size=cfg.vocab_size),
            "b": ShardStream([p_b], seq_len=8, expected_vocab_size=cfg.vocab_size),
        }

    model = ChatterLM(cfg)
    opt = build_optimizer(model, lr=1e-3)
    sched = WSDSchedule(peak_lr=1e-3, warmup_steps=2)
    tcfg = TrainConfig(
        grad_accum=2,
        max_steps=6,
        log_every=2,
        eval_every=3,
        eval_batches=2,
        ckpt_every=3,
        keep_last=2,
        out_dir=tmp_path / "run_full",
        use_amp=False,
    )
    state = run_training(
        tcfg,
        model,
        opt,
        sched,
        make_loader(),
        torch.device("cpu"),
        val_streams=make_vals(),
        sample_fn=lambda _: [("hi", "LULW")],
    )
    assert state.step == 6
    assert state.tokens_seen == 6 * 2 * 2 * 8

    records = [
        json.loads(line) for line in (tcfg.out_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in records if r["type"] == "train"] == [2, 4, 6]
    assert [r["step"] for r in records if r["type"] == "eval"] == [3, 6]
    for row in [r for r in records if r["type"] == "eval"]:
        for dom in ("a", "b"):
            assert "loss" in row["val"][dom] and "ppl" in row["val"][dom]

    assert [
        json.loads(line)["step"]
        for line in (tcfg.out_dir / "samples.jsonl").read_text().splitlines()
    ] == [3, 6]
    assert (tcfg.out_dir / "checkpoints" / "step_00000003.pt").exists()
    assert (tcfg.out_dir / "checkpoints" / "step_00000006.pt").exists()

    model2 = ChatterLM(cfg)
    opt2 = build_optimizer(model2, lr=1e-3)
    loader2 = make_loader()
    meta = load_checkpoint(
        tcfg.out_dir / "checkpoints" / "step_00000003.pt",
        model=model2,
        optimizer=opt2,
        loader=loader2,
    )
    state2 = run_training(
        replace(tcfg, out_dir=tmp_path / "run_resume"),
        model2,
        opt2,
        sched,
        loader2,
        torch.device("cpu"),
        val_streams=make_vals(),
        start_step=meta.step,
        start_tokens=meta.tokens_seen,
    )
    assert state2.step == 6
    assert state2.tokens_seen == state.tokens_seen
    for p1, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        torch.testing.assert_close(p1, p2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_gpu_amp_smoke(tmp_path: Path) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _make_cfg(sdpa_backend="flash")
    shard = write_shard(
        tmp_path / "g.bin",
        np.arange(0, 500, dtype=np.int64) % cfg.vocab_size,
        vocab_size=cfg.vocab_size,
    )
    model = ChatterLM(cfg).to(device)
    opt = build_optimizer(model, lr=1e-3)
    sched = WSDSchedule(peak_lr=1e-3, warmup_steps=1)
    loader = MixedShardLoader(
        {"g": ShardStream([shard], seq_len=8, expected_vocab_size=cfg.vocab_size)},
        {"g": 1.0},
        batch_size=2,
        seed=0,
    )
    tcfg = TrainConfig(
        grad_accum=2,
        max_steps=2,
        log_every=1,
        eval_every=2,
        eval_batches=1,
        ckpt_every=2,
        out_dir=tmp_path / "gpu_run",
        use_amp=True,
    )

    state = run_training(
        tcfg,
        model,
        opt,
        sched,
        loader,
        device,
        val_streams={"g": ShardStream([shard], seq_len=8, expected_vocab_size=cfg.vocab_size)},
    )
    assert state.step == 2
    assert all(torch.isfinite(p).all() for p in model.parameters())
