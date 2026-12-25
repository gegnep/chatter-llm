import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from chatter.model import ChatterLM, ModelConfig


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


def _check_autocast_step(
    model: ChatterLM, x: torch.Tensor, y: torch.Tensor, device_type: str
) -> None:
    with torch.autocast(device_type, dtype=torch.bfloat16):
        logits, loss = model(x, targets=y)
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()
    assert loss is not None and loss.dtype == torch.float32 and torch.isfinite(loss)

    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_invalid_inputs():
    cfg = _make_cfg()
    model = ChatterLM(cfg)

    with pytest.raises(ValueError):
        model(torch.randint(0, cfg.vocab_size, (8,)))
    with pytest.raises(ValueError):
        model(torch.randint(0, cfg.vocab_size, (2, 4, 8)))
    with pytest.raises(ValueError):
        model(torch.randint(0, cfg.vocab_size, (2, 4)), torch.randint(0, cfg.vocab_size, (8,)))
    with pytest.raises(ValueError):
        model(torch.randint(0, cfg.vocab_size, (2, 4)), start_pos=31)


def test_param_counts_and_weight_tying():
    with torch.device("meta"):
        sanity = ChatterLM(ModelConfig.sanity())
        target = ChatterLM(ModelConfig.target())
        sanity_notie = ChatterLM(replace(ModelConfig.sanity(), tie_embeddings=False))
        sanity_noqknorm = ChatterLM(replace(ModelConfig.sanity(), qk_norm=False))
        assert sum(p.numel() for p in sanity.parameters()) == sanity.cfg.estimate_params()
        assert sum(p.numel() for p in target.parameters()) == target.cfg.estimate_params()
        assert (
            sum(p.numel() for p in sanity_notie.parameters()) == sanity_notie.cfg.estimate_params()
        )
        assert (
            sum(p.numel() for p in sanity_noqknorm.parameters())
            == sanity_noqknorm.cfg.estimate_params()
        )
        assert sanity.lm_head.weight is sanity.tok_emb.weight
        assert sanity_notie.lm_head.weight is not sanity_notie.tok_emb.weight


def test_init_scales_and_step0_loss():
    torch.manual_seed(0)
    cfg = _make_cfg(d_model=256, n_layers=8, n_heads=8, n_kv_heads=4, d_ff=512, vocab_size=4096)
    model = ChatterLM(cfg)
    expected_resid = 0.02 / math.sqrt(2 * cfg.n_layers)

    assert abs(model.tok_emb.weight.std().item() - 0.02) < 2e-3
    assert abs(model.layers[0].attn.w_q.weight.std().item() - 0.02) < 2e-3
    assert abs(model.layers[0].attn.w_o.weight.std().item() - expected_resid) < 2e-3
    assert abs(model.layers[0].mlp.w_down.weight.std().item() - expected_resid) < 2e-3
    torch.testing.assert_close(model.final_norm.weight, torch.ones_like(model.final_norm.weight))

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(ids, targets=targets)
    assert loss is not None and abs(loss.item() - math.log(cfg.vocab_size)) < 0.5


def test_causal_no_future_leak():
    torch.manual_seed(0)
    cfg = _make_cfg()
    model = ChatterLM(cfg)
    t = 5

    ids1 = torch.randint(0, cfg.vocab_size, (2, 12))
    ids2 = ids1.clone()
    ids2[:, t + 1 :] = (ids2[:, t + 1 :] + 1) % cfg.vocab_size
    logits1, _ = model(ids1)
    logits2, _ = model(ids2)
    torch.testing.assert_close(logits1[:, : t + 1, :], logits2[:, : t + 1, :])
    assert not torch.allclose(logits1[:, t + 1 :, :], logits2[:, t + 1 :, :])

    captured = {}

    def save_emb(_module, _inp, out):
        out.retain_grad()
        captured["emb"] = out

    handle = model.tok_emb.register_forward_hook(save_emb)
    try:
        logits, _ = model(ids1)
        logits[:, t, :].sum().backward()
    finally:
        handle.remove()
    g = captured["emb"].grad
    assert g is not None
    torch.testing.assert_close(g[:, t + 1 :, :], torch.zeros_like(g[:, t + 1 :, :]))
    assert g[:, : t + 1, :].abs().sum() > 0


def test_loss_and_ignore_index():
    torch.manual_seed(0)
    cfg = _make_cfg()
    model = ChatterLM(cfg)

    seq = torch.randint(0, cfg.vocab_size, (2, 13))
    x = seq[:, :-1]
    y = seq[:, 1:]

    logits, loss_none = model(x)
    assert loss_none is None
    assert logits.shape == (2, 12, cfg.vocab_size)

    y_masked = y.clone()
    y_masked[:, :6] = -100
    _, loss_masked = model(x, targets=y_masked)

    ref = F.cross_entropy(
        logits[:, 6:, :].float().reshape(-1, cfg.vocab_size), y[:, 6:].reshape(-1)
    )
    torch.testing.assert_close(loss_masked, ref)


def test_single_batch_overfit():
    torch.manual_seed(0)
    cfg = _make_cfg(vocab_size=128)
    model = ChatterLM(cfg)

    seq = torch.randint(0, cfg.vocab_size, (2, 17))
    x = seq[:, :-1]
    y = seq[:, 1:]

    with torch.no_grad():
        _, init_loss = model(x, targets=y)
    assert init_loss is not None
    assert abs(init_loss.item() - math.log(cfg.vocab_size)) < 0.8

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )
    for _ in range(30):
        opt.zero_grad()
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()
        opt.step()
    assert loss.item() < 1.0


def test_bf16_autocast_and_grads():
    torch.manual_seed(0)
    cfg = _make_cfg()
    model = ChatterLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))

    _check_autocast_step(model, x, y, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_gpu_flash_bf16():
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _make_cfg(sdpa_backend="flash")
    model = ChatterLM(cfg).to(device)
    x = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 16), device=device)

    _check_autocast_step(model, x, y, "cuda")
