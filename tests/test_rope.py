import pytest
import torch

from chatter.model.rope import RotaryEmbedding


@pytest.mark.parametrize(
    "kwargs",
    [
        {"head_dim": 0, "max_seq_len": 16},
        {"head_dim": 63, "max_seq_len": 16},
        {"head_dim": 64, "max_seq_len": 0},
        {"head_dim": 64, "max_seq_len": 16, "theta": -1.0},
    ],
)
def test_invalid_init(kwargs):
    with pytest.raises(ValueError):
        RotaryEmbedding(**kwargs)


def test_invalid_forward():
    rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)

    with pytest.raises(ValueError):
        rope(torch.randn(16), k)
    with pytest.raises(ValueError):
        rope(q, torch.randn(2, 8, 16))
    with pytest.raises(ValueError):
        rope(q, torch.randn(2, 4, 8, 8))
    with pytest.raises(ValueError):
        rope(q, torch.randn(2, 4, 4, 16))
    with pytest.raises(ValueError):
        rope(q, k, start_pos=-1)
    with pytest.raises(ValueError):
        rope(q, k, start_pos=25)


def test_rope_geometry():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=64, max_seq_len=64)

    q = torch.randn(2, 4, 16, 64)
    k = torch.randn(2, 2, 16, 64)
    q_rot, k_rot = rope(q, k)

    torch.testing.assert_close(q_rot[:, :, 0, :], q[:, :, 0, :])
    torch.testing.assert_close(k_rot[:, :, 0, :], k[:, :, 0, :])
    torch.testing.assert_close(
        torch.linalg.vector_norm(q_rot, dim=-1), torch.linalg.vector_norm(q, dim=-1)
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(k_rot, dim=-1), torch.linalg.vector_norm(k, dim=-1)
    )

    q0 = torch.randn(1, 1, 1, 64)
    k0 = torch.randn(1, 1, 1, 64)

    q_rep, k_rep = rope(q0.expand(1, 1, 40, 64), k0.expand(1, 1, 40, 64))
    dot_base = torch.dot(q_rep[0, 0, 14], k_rep[0, 0, 9])  # gap +5
    dot_shifted = torch.dot(q_rep[0, 0, 31], k_rep[0, 0, 26])  # same gap +7
    dot_diff = torch.dot(q_rep[0, 0, 14], k_rep[0, 0, 10])  # diff gap +4

    torch.testing.assert_close(dot_base, dot_shifted)
    assert not torch.allclose(dot_base, dot_diff)


def test_gqa_start_pos_grads_and_bf16():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=64, max_seq_len=32)

    q = torch.randn(2, 12, 16, 64, requires_grad=True)
    k = torch.randn(2, 4, 16, 64, requires_grad=True)

    q_full, k_full = rope(q, k)
    assert q_full.shape == q.shape and k_full.shape == k.shape

    q_step, k_step = rope(q[:, :, 11:12, :], k[:, :, 11:12, :], start_pos=11)
    torch.testing.assert_close(q_step, q_full[:, :, 11:12, :])
    torch.testing.assert_close(k_step, k_full[:, :, 11:12, :])

    q_step, k_step = rope(q[:, :, 8:12, :], k[:, :, 8:12, :], start_pos=8)
    torch.testing.assert_close(q_step, q_full[:, :, 8:12, :])
    torch.testing.assert_close(k_step, k_full[:, :, 8:12, :])

    (q_full.sum() + k_full.sum()).backward()
    assert q.grad is not None
    assert k.grad is not None
    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k.grad).all()

    q_bf16 = torch.randn(2, 12, 8, 64, dtype=torch.bfloat16)
    k_bf16 = torch.randn(2, 4, 8, 64, dtype=torch.bfloat16)

    q_out, k_out = rope(q_bf16, k_bf16)
    assert q_out.dtype == torch.bfloat16
    assert k_out.dtype == torch.bfloat16
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        q_out, k_out = rope(q_bf16, k_bf16)
        assert q_out.dtype == torch.bfloat16
        assert k_out.dtype == torch.bfloat16

    assert list(rope.parameters()) == []
    assert len(rope.state_dict()) == 0
