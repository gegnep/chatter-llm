import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.attention import SDPBackend, sdpa_kernel

from chatter.model.config import ModelConfig
from chatter.model.norm import RMSNorm
from chatter.model.rope import RotaryEmbedding
from chatter.model.cache import KVCache

_SDPA_BACKEND_MAP = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
}


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.kv_groups = cfg.kv_groups
        self.sdpa_backend = cfg.sdpa_backend

        if self.kv_groups > 1 and self.sdpa_backend == "flash":
            self.use_native_gqa = True
        else:
            self.use_native_gqa = False

        self.w_q = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.w_o = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

        if cfg.qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def extra_repr(self) -> str:
        return f"n_heads={self.n_heads}, n_kv_heads={self.n_kv_heads}, head_dim={self.head_dim}, qk_norm={self.q_norm is not None}, sdpa_backend={self.sdpa_backend!r}"

    def _sdpa_context(self):
        if self.sdpa_backend == "auto":
            return contextlib.nullcontext()
        return sdpa_kernel(_SDPA_BACKEND_MAP[self.sdpa_backend])

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        start_pos: int = 0,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected [B, T, {self.d_model}], got {tuple(x.shape)}")
        bsz, seq_len, _ = x.shape

        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = rope(q, k, start_pos=start_pos)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v, start_pos)
            k = k.to(q.dtype)
            v = v.to(q.dtype)

        if kv_cache is None or start_pos == 0:
            attn_mask = None
            is_causal = True
        elif seq_len == 1:
            attn_mask = None
            is_causal = False
        else:
            is_causal = False
            total_len = k.shape[2]
            q_pos = torch.arange(start_pos, total_len, device=q.device)[:, None]  # [T_q, 1]
            k_pos = torch.arange(total_len, device=q.device)[None, :]  # [1, T_k]
            attn_mask = k_pos <= q_pos  # [T_q, T_k]

        use_native_gqa = self.use_native_gqa and (attn_mask is None)
        if self.kv_groups > 1 and not use_native_gqa:
            k = k.repeat_interleave(self.kv_groups, dim=1)
            v = v.repeat_interleave(self.kv_groups, dim=1)

        if attn_mask is not None and self.sdpa_backend == "flash":
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=use_native_gqa
                )
        else:
            with self._sdpa_context():
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=use_native_gqa
                )

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.w_o(y)
