from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from chatter.model.config import ModelConfig
from chatter.model.mlp import SwiGLUMLP


def _make_cfg(**overrides) -> ModelConfig:
    base = ModelConfig(
        d_model=64,
        n_layers=1,
        n_heads=8,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        sdpa_backend="math",
    )
    return replace(base, **overrides)


def test_invalid_inputs():
    cfg = _make_cfg()
    mlp = SwiGLUMLP(cfg)

    with pytest.raises(ValueError):
        mlp(torch.randn(8, 64))
    with pytest.raises(ValueError):
        mlp(torch.randn(2, 1, 8, 64))
    with pytest.raises(ValueError):
        mlp(torch.randn(2, 8, 32))


def test_shapes_params_and_biases():
    cfg = _make_cfg()
    mlp = SwiGLUMLP(cfg)
    x = torch.randn(2, 12, cfg.d_model)

    assert mlp(x).shape == x.shape

    n_params = sum(p.numel() for p in mlp.parameters())
    assert n_params == (3 * cfg.d_model * cfg.d_ff)

    assert mlp.w_gate.bias is None
    assert mlp.w_up.bias is None
    assert mlp.w_down.bias is None


def test_token_independence():
    torch.manual_seed(0)
    cfg = _make_cfg()
    mlp = SwiGLUMLP(cfg)
    t = 5

    x1 = torch.randn(2, 12, cfg.d_model)
    x2 = x1.clone()
    x2[:, t, :] = torch.randn_like(x2[:, t, :])
    out1 = mlp(x1)
    out2 = mlp(x2)
    torch.testing.assert_close(out1[:, :t, :], out2[:, :t, :])
    torch.testing.assert_close(out1[:, t + 1 :, :], out2[:, t + 1 :, :])
    assert not torch.allclose(out1[:, t, :], out2[:, t, :])

    x = torch.randn(2, 12, cfg.d_model, requires_grad=True)
    out = mlp(x)
    out[:, t, :].sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad[:, :t, :], torch.zeros_like(x.grad[:, :t, :]))
    torch.testing.assert_close(x.grad[:, t + 1 :, :], torch.zeros_like(x.grad[:, t + 1 :, :]))
    assert x.grad[:, t, :].abs().sum() > 0


def test_manual_reference_parity():
    torch.manual_seed(0)
    cfg = _make_cfg()
    mlp = SwiGLUMLP(cfg)
    x = torch.randn(2, 10, cfg.d_model)

    out = mlp(x)

    gate = F.silu(x @ mlp.w_gate.weight.T)
    up = x @ mlp.w_up.weight.T
    ref = (gate * up) @ mlp.w_down.weight.T

    torch.testing.assert_close(out, ref)


def test_bf16_autocast_and_grads():
    torch.manual_seed(0)
    cfg = _make_cfg()

    x_bf16 = torch.randn(2, 12, cfg.d_model, dtype=torch.bfloat16)
    mlp_bf16 = SwiGLUMLP(cfg).to(torch.bfloat16)
    assert mlp_bf16(x_bf16).dtype == torch.bfloat16

    mlp_fp32 = SwiGLUMLP(cfg)
    x = torch.randn(2, 12, cfg.d_model, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = mlp_fp32(x)
    assert out.dtype == torch.bfloat16

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in mlp_fp32.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_gpu_bf16_parity():
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _make_cfg()
    x0 = torch.randn(2, 16, cfg.d_model, device=device)

    ref_mlp = SwiGLUMLP(cfg).to(device=device)
    x_ref = x0.clone().detach().requires_grad_(True)

    ref_out = ref_mlp(x_ref)
    grad_out = torch.randn_like(ref_out)
    ref_out.backward(grad_out)
    assert x_ref.grad is not None

    mlp = SwiGLUMLP(cfg).to(device=device, dtype=torch.bfloat16)
    mlp.load_state_dict(ref_mlp.state_dict())

    x = x0.to(torch.bfloat16).detach().requires_grad_(True)
    out = mlp(x)
    out.backward(grad_out.to(torch.bfloat16))
    assert torch.isfinite(out).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    torch.testing.assert_close(out.float(), ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x.grad.float(), x_ref.grad, rtol=2e-2, atol=2e-2)
