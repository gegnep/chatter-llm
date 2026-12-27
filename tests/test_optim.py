import itertools
import math
from dataclasses import replace

import pytest
import torch

from chatter.model import ChatterLM, ModelConfig
from chatter.train.optim import VALID_DECAY_TYPES, WSDSchedule, build_optimizer, set_lr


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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"peak_lr": 0.0, "warmup_steps": 10},
        {"peak_lr": 1e-3, "warmup_steps": 10, "decay_start_step": 5, "decay_steps": 10},
        {"peak_lr": math.inf, "warmup_steps": 10},
        {"peak_lr": 1e-3, "min_lr": 1e-2, "warmup_steps": 10},
        {"peak_lr": 1e-3, "min_lr": -1.0, "warmup_steps": 10},
        {"peak_lr": 1e-3, "warmup_steps": -1},
        {"peak_lr": 1e-3, "warmup_steps": 10, "decay_steps": -1},
        {"peak_lr": 1e-3, "warmup_steps": 10, "decay_start_step": 15, "decay_steps": 0},
        {
            "peak_lr": 1e-3,
            "warmup_steps": 10,
            "decay_steps": 10,
            "decay_start_step": 15,
            "decay_type": "bogus",
        },
    ],
)
def test_wsd_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        WSDSchedule(**kwargs)

    with pytest.raises(ValueError):
        WSDSchedule(peak_lr=1e-3, warmup_steps=4).lr_at(-1)


def test_wsd_phases_and_decay_types() -> None:
    sched = WSDSchedule(peak_lr=1e-3, warmup_steps=4)
    assert sched.lr_at(0) == pytest.approx(2.5e-4)
    assert sched.lr_at(3) == pytest.approx(1e-3)
    assert sched.lr_at(100_000) == pytest.approx(1e-3)

    sched = WSDSchedule(peak_lr=1e-3, warmup_steps=0)
    assert sched.lr_at(0) == pytest.approx(1e-3)

    for decay_type in VALID_DECAY_TYPES:
        sched = WSDSchedule(
            peak_lr=1e-3,
            min_lr=1e-4,
            warmup_steps=4,
            decay_start_step=10,
            decay_steps=20,
            decay_type=decay_type,
        )
        assert sched.lr_at(10) == pytest.approx(sched.peak_lr)
        match decay_type:
            case "1-sqrt":
                assert sched.lr_at(20) == pytest.approx(1e-4 + 9e-4 * (1.0 - math.sqrt(0.5)))
            case "cosine":
                assert sched.lr_at(20) == pytest.approx(5.5e-4)
            case "linear":
                assert sched.lr_at(20) == pytest.approx(5.5e-4)
        assert sched.lr_at(30) == pytest.approx(sched.min_lr)
        assert sched.lr_at(99) == pytest.approx(sched.min_lr)
        lrs = [sched.lr_at(s) for s in range(10, 31)]
        assert all(a > b for a, b in itertools.pairwise(lrs))


def test_build_optimizer_param_groups_and_set_lr() -> None:
    for tie in (True, False):
        model = ChatterLM(_make_cfg(tie_embeddings=tie))
        opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)
        assert len(opt.param_groups) == 2
        decay_g, no_decay_g = opt.param_groups
        assert decay_g["weight_decay"] == 0.1
        assert all(p.ndim >= 2 for p in decay_g["params"])
        assert no_decay_g["weight_decay"] == 0.0
        assert all(p.ndim < 2 for p in no_decay_g["params"])
        assert decay_g["betas"] == (0.9, 0.95)
        assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == sum(
            p.numel() for p in model.parameters()
        )

    frozen = model.final_norm.weight
    frozen.requires_grad_(False)
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)
    assert all(p is not frozen for g in opt.param_groups for p in g["params"])

    set_lr(optimizer=opt, lr=2e-4)
    assert all(g["lr"] == 2e-4 for g in opt.param_groups)
    set_lr(optimizer=opt, lr=0.0)
    assert all(g["lr"] == 0.0 for g in opt.param_groups)
    with pytest.raises(ValueError):
        set_lr(opt, -1e-4)
    with pytest.raises(ValueError):
        build_optimizer(model, lr=0.0)
    with pytest.raises(ValueError):
        build_optimizer(model, lr=1e-3, weight_decay=-0.1)
    with pytest.raises(ValueError):
        build_optimizer(model, lr=1e-3, betas=(1.0, 0.95))
    with pytest.raises(ValueError):
        build_optimizer(model, lr=1e-3, eps=0.0)

    for p in model.parameters():
        p.requires_grad_(False)
    with pytest.raises(ValueError):
        build_optimizer(model, lr=1e-3)


def test_zero_grad_weight_decay_isolation() -> None:
    torch.manual_seed(0)
    model = ChatterLM(_make_cfg())
    lr, wd = 0.1, 0.1
    opt = build_optimizer(model, lr=lr, weight_decay=wd)

    w_before = model.layers[0].attn.w_q.weight.detach().clone()
    n_before = model.final_norm.weight.detach().clone()

    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    torch.testing.assert_close(model.layers[0].attn.w_q.weight, w_before * (1.0 - lr * wd))
    torch.testing.assert_close(model.final_norm.weight, n_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_gpu_fused_adamw_parity() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _make_cfg(sdpa_backend="flash")

    m_fused = ChatterLM(cfg).to(device)
    m_unfused = ChatterLM(cfg).to(device)
    m_unfused.load_state_dict(m_fused.state_dict())

    opt_fused = build_optimizer(m_fused, lr=1e-3)
    opt_unfused = build_optimizer(m_unfused, lr=1e-3, fused=False)
    assert opt_fused.defaults["fused"] is True
    assert opt_unfused.defaults["fused"] is False

    x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 16), device=device)

    for model, opt in ((m_fused, opt_fused), (m_unfused, opt_unfused)):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, targets=y)
            assert loss is not None
        loss.backward()
        opt.step()

    for (
        p1,
        p2,
    ) in zip(m_fused.parameters(), m_unfused.parameters(), strict=True):
        assert torch.isfinite(p1).all()
        torch.testing.assert_close(p1, p2, rtol=1e-4, atol=1e-5)
