import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from chatter.model.attention import CausalSelfAttention
from chatter.model.config import ModelConfig
from chatter.model.rope import RotaryEmbedding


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
    attn = CausalSelfAttention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)

    with pytest.raises(ValueError):
        attn(torch.randn(8, 64), rope)
    with pytest.raises(ValueError):
        attn(torch.randn(2, 1, 8, 64), rope)
    with pytest.raises(ValueError):
        attn(torch.randn(2, 8, 32), rope)


def test_shapes_params_and_toggles():
    cfg = _make_cfg()
    attn = CausalSelfAttention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)
    x = torch.randn(2, 12, cfg.d_model)

    assert attn(x, rope).shape == x.shape

    n_params = sum(p.numel() for p in attn.parameters())
    assert n_params == (
        2 * cfg.d_model * cfg.d_model
        + 2 * cfg.d_model * (cfg.n_kv_heads * cfg.head_dim)
        + 2 * cfg.head_dim
    )

    cfg = _make_cfg(qk_norm=False)
    attn = CausalSelfAttention(cfg)
    n_params = sum(p.numel() for p in attn.parameters())
    assert attn.q_norm is None and attn.k_norm is None
    assert n_params == (
        2 * cfg.d_model * cfg.d_model + 2 * cfg.d_model * (cfg.n_kv_heads * cfg.head_dim)
    )

    cfg = _make_cfg(n_kv_heads=8, n_heads=8)
    attn = CausalSelfAttention(cfg)
    x = torch.randn(2, 12, cfg.d_model)
    assert attn.kv_groups == 1
    assert attn(x, rope).shape == x.shape


def test_causal_no_future_leak():
    torch.manual_seed(0)
    cfg = _make_cfg()
    attn = CausalSelfAttention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)

    # Forward leak check:
    x1 = torch.randn(2, 12, cfg.d_model)
    x2 = x1.clone()
    x2[:, 6:, :] = torch.randn_like(x2[:, 6:, :])
    out1 = attn(x1, rope)
    out2 = attn(x2, rope)
    torch.testing.assert_close(out1[:, :6, :], out2[:, :6, :])
    assert not torch.allclose(out1[:, 6:, :], out2[:, 6:, :])

    # Backward leak check:
    x = torch.randn(2, 12, cfg.d_model, requires_grad=True)
    out = attn(x, rope)
    loss = out[:, 5, :].sum()
    loss.backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad[:, 6:, :], torch.zeros_like(x.grad[:, 6:, :]))
    assert x.grad[:, :6, :].abs().sum() > 0


def test_manual_reference_parity():
    torch.manual_seed(0)
    cfg = _make_cfg()
    attn = CausalSelfAttention(cfg)
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)
    x = torch.randn(2, 10, cfg.d_model)
    bsz, seq_len, _ = x.shape

    out = attn(x, rope)

    q = attn.w_q(x).view(bsz, seq_len, cfg.n_heads, cfg.head_dim).transpose(1, 2)
    k = attn.w_k(x).view(bsz, seq_len, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
    v = attn.w_v(x).view(bsz, seq_len, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)

    q = attn.q_norm(q)
    k = attn.k_norm(k)
    q, k = rope(q, k)
    k = k.repeat_interleave(cfg.kv_groups, dim=1)
    v = v.repeat_interleave(cfg.kv_groups, dim=1)

    # [B, H, T, d_h] @ [B, H, d_h, T] -> [B, H, T, T]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(cfg.head_dim)

    # mask upper triangle (future tokens s > t), [T, T] -> [B, H, T, T]
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)  # [B, H, T, T]
    y = probs @ v  # [B, H, T, d_h]

    y = y.transpose(1, 2).contiguous().view(bsz, seq_len, cfg.d_model)
    ref = attn.w_o(y)
    torch.testing.assert_close(out, ref)


def test_bf16_autocast_and_grads():
    torch.manual_seed(0)
    cfg = _make_cfg()
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)

    x_bf16 = torch.randn(2, 8, cfg.d_model, dtype=torch.bfloat16)
    attn_bf16 = CausalSelfAttention(cfg).to(torch.bfloat16)
    assert attn_bf16(x_bf16, rope).dtype == torch.bfloat16

    attn_fp32 = CausalSelfAttention(cfg)
    x = torch.randn(2, 8, cfg.d_model, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = attn_fp32(x, rope)
    assert out.dtype == torch.bfloat16

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in attn_fp32.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_gpu_sdpa_backends():
    torch.manual_seed(0)
    device = torch.device("cuda")
    base_cfg = _make_cfg(sdpa_backend="math")
    rope = RotaryEmbedding(base_cfg.head_dim, base_cfg.max_seq_len).to(device)
    x0 = torch.randn(2, 16, base_cfg.d_model, device=device, dtype=torch.bfloat16)

    ref_attn = CausalSelfAttention(base_cfg).to(device=device, dtype=torch.bfloat16)
    x_ref = x0.clone().detach().requires_grad_(True)

    ref_out = ref_attn(x_ref, rope)
    grad_out = torch.randn_like(ref_out)
    ref_out.backward(grad_out)
    assert x_ref.grad is not None

    for backend in ("efficient", "flash"):
        attn = CausalSelfAttention(replace(base_cfg, sdpa_backend=backend)).to(
            device=device, dtype=torch.bfloat16
        )
        attn.load_state_dict(ref_attn.state_dict())

        x = x0.clone().detach().requires_grad_(True)
        out = attn(x, rope)
        out.backward(grad_out)
        assert torch.isfinite(out).all()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
