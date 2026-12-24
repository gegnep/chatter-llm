import pytest
import torch
import torch.nn.functional as F

from chatter.model.norm import RMSNorm


def test_invalid_config():
    with pytest.raises(ValueError):
        RMSNorm(dim=0)
    with pytest.raises(ValueError):
        RMSNorm(dim=-1)
    with pytest.raises(ValueError):
        RMSNorm(dim=16, eps=0.0)
    with pytest.raises(ValueError):
        RMSNorm(dim=16, eps=-1)


def test_torch_parity():
    torch.manual_seed(0)
    dim = 32
    for dtype in (torch.float32, torch.bfloat16):
        norm = RMSNorm(dim).to(dtype)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)

        x1 = torch.randn(2, 4, dim, dtype=dtype, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        w2 = norm.weight.detach().clone().requires_grad_(True)

        y1 = norm(x1)
        y2 = F.rms_norm(x2, (dim,), w2, norm.eps)
        torch.testing.assert_close(y1, y2)

        grad_out = torch.randn_like(y1)
        y1.backward(grad_out)
        y2.backward(grad_out)

        torch.testing.assert_close(x1.grad, x2.grad)
        torch.testing.assert_close(norm.weight.grad, w2.grad)


def test_shapes():
    norm = RMSNorm(64)
    x3d = torch.randn(2, 8, 64)
    assert norm(x3d).shape == x3d.shape
    x4d = torch.randn(2, 4, 8, 64)
    assert norm(x4d).shape == x4d.shape


def test_scale_sign():
    torch.manual_seed(0)
    norm = RMSNorm(32)
    x = torch.randn(2, 8, 32)
    torch.testing.assert_close(norm(7.5 * x), norm(x), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(norm(-x), -norm(x), rtol=1e-4, atol=1e-4)


def test_type_preservation():
    x_bf16 = torch.randn(2, 4, 32, dtype=torch.bfloat16)

    norm_bf16 = RMSNorm(32).to(torch.bfloat16)
    assert norm_bf16(x_bf16).dtype == torch.bfloat16

    norm_fp32 = RMSNorm(32)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert norm_fp32(x_bf16).dtype == torch.bfloat16


def test_zero_stability():
    norm = RMSNorm(32)
    z = torch.zeros(2, 4, 32)
    out = norm(z)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.zeros_like(z))
