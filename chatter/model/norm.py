import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0 or eps <= 0:
            raise ValueError(f"dim ({dim}) and eps ({eps}) must be positive")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def extra_repr(self) -> str:
        return f"dim={self.weight.shape[0]}, eps={self.eps}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()

        mean_sq = x_f32.pow(2).mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(mean_sq + self.eps)
        out = x_f32 * inv_rms * self.weight.float()
        return out.to(x.dtype)
