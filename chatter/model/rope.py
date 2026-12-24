import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be > 0 and even")
        if max_seq_len <= 0 or theta <= 0:
            raise ValueError(f"max_seq_len ({max_seq_len}) and theta ({theta}) must be > 0")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )  # [head_dim // 2]
        positions = torch.arange(max_seq_len, dtype=torch.float32)  # [max_seq_len]
        angles = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]

        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, max_seq_len={self.max_seq_len}, theta={self.theta}"

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = self.head_dim // 2
        x_f32 = x.float()
        x1 = x_f32[..., :half]
        x2 = x_f32[..., half:]

        out1 = x1 * cos.float() - x2 * sin.float()
        out2 = x2 * cos.float() + x1 * sin.float()
        combined = torch.cat([out1, out2], dim=-1)

        return combined.to(x.dtype)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q: [B, n_heads, T, head_dim] k: [B, n_kv_heads, T, head_dim]
        if q.ndim != 4 or k.ndim != 4:
            raise ValueError(f"q ({q.ndim}) and k ({k.ndim}) should be 4D!")
        seq_len = q.shape[-2]

        if q.shape[-1] != self.head_dim or k.shape[-1] != self.head_dim:
            raise ValueError(
                f"head_dim ({self.head_dim}) should match in q ({q.shape[-1]}) and k ({k.shape[-1]})"
            )
        if k.shape[-2] != seq_len:
            raise ValueError(f"seq_len ({seq_len}) should match in k ({k.shape[-2]})")
        if start_pos < 0 or start_pos + seq_len > self.max_seq_len:
            raise ValueError(
                f"start_pos ({start_pos}) less than zero, or exceeds max_seq_len ({self.max_seq_len}) with seq_len ({seq_len})"
            )

        # [T, half] -> [1, 1, T, half]
        slice_cos = self.cos[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
        slice_sin = self.sin[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
        return self._rotate(q, slice_cos, slice_sin), self._rotate(k, slice_cos, slice_sin)
