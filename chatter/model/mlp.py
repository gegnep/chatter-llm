import torch
import torch.nn as nn
import torch.nn.functional as F

from chatter.model.config import ModelConfig


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.d_ff = cfg.d_ff

        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, d_ff={self.d_ff}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected [B, T, {self.d_model}], got {tuple(x.shape)}")
        gated = F.silu(self.w_gate(x)) * self.w_up(x)  # [B, T, d_ff]
        return self.w_down(gated)  # [B, T, d_model]
