import torch

from chatter.model.config import ModelConfig


class KVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        batch_size: int,
        max_seq_len: int | None = None,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if max_seq_len is None:
            max_seq_len = cfg.max_seq_len
        if batch_size <= 0:
            raise ValueError(f"expected batch_size > 0, got {batch_size}")
        if not (0 < max_seq_len <= cfg.max_seq_len):
            raise ValueError(f"expected 0 < max_seq_len <= cfg.max_seq_len, got {max_seq_len}")

        self.n_layers = cfg.n_layers
        self.batch_size = batch_size
        self.n_kv_heads = cfg.n_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = cfg.head_dim
        self.device = torch.device(device)
        self.dtype = dtype
        self.seq_len = 0

        shape = (self.batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim)
        self.k_cache: list[torch.Tensor] = [
            torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(self.n_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(self.n_layers)
        ]

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not (0 <= layer_idx < self.n_layers):
            raise ValueError(f"expected 0 <= layer_idx < n_layers, got {layer_idx}")
        if k.ndim != 4 or v.shape != k.shape:
            raise ValueError(
                f"expected k, v ndim == 4 and same shape, got {k.ndim}, {v.ndim} {k.shape}, {v.shape}"
            )
        if not (
            (k.shape[0], k.shape[1], k.shape[3])
            == (self.batch_size, self.n_kv_heads, self.head_dim)
        ):
            raise ValueError(
                f"expected k shape @ 1, 2, 3: batch_size, n_kv_heads, head_dim, got {k.shape[0], k.shape[1], k.shape[3]}"
            )
        t_new = k.shape[2]
        if not (start_pos >= 0 and t_new > 0 and start_pos + t_new <= self.max_seq_len):
            raise ValueError(f"overflow!")
        end_pos = start_pos + t_new

        k_buf = self.k_cache[layer_idx]
        v_buf = self.v_cache[layer_idx]

        k_buf[:, :, start_pos:end_pos, :] = k.to(device=self.device, dtype=self.dtype)
        v_buf[:, :, start_pos:end_pos, :] = v.to(device=self.device, dtype=self.dtype)

        return k_buf[:, :, :end_pos, :], v_buf[:, :, :end_pos, :]

    def advance(self, n_tokens: int) -> None:
        if n_tokens < 0:
            raise ValueError(f"expected n_tokens >= 0, got {n_tokens}")
        if not self.seq_len + n_tokens <= self.max_seq_len:
            raise ValueError(
                f"expected n_tokens + seq_len <= max_seq_len, got {n_tokens + self.seq_len} <= {self.max_seq_len}"
            )
        self.seq_len += n_tokens

    def reset(self) -> None:
        self.seq_len = 0

    def memory_bytes(self) -> int:
        return 2 * self.n_layers * self.k_cache[0].numel() * self.k_cache[0].element_size()
