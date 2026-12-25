import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from chatter.model.attention import CausalSelfAttention
from chatter.model.config import ModelConfig
from chatter.model.mlp import SwiGLUMLP
from chatter.model.norm import RMSNorm
from chatter.model.rope import RotaryEmbedding


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, start_pos: int = 0) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rope, start_pos=start_pos)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class ChatterLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, theta=cfg.rope_theta)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for block in self.layers:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None, start_pos: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError(f"expected [B, T], got {tuple(input_ids.shape)}")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError(f"targets shape {tuple(targets.shape)} != {tuple(input_ids.shape)}")

        x = self.tok_emb(input_ids)
        for block in self.layers:
            x = block(x, self.rope, start_pos=start_pos)
        x = self.final_norm(x)  # [B, T, d_model]
        logits = self.lm_head(x)  # [B, T, vocab_size]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss
