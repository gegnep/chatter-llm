from dataclasses import dataclass

VALID_SDPA_BACKENDS = ("efficient", "flash", "math", "auto")


@dataclass(frozen=True)
class ModelConfig:
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int

    vocab_size: int = 32_768
    max_seq_len: int = 2048
    norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    qk_norm: bool = True
    tie_embeddings: bool = True
    sdpa_backend: str = "flash"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    def __post_init__(self) -> None:
        if (
            self.d_model <= 0
            or self.n_layers <= 0
            or self.n_heads <= 0
            or self.n_kv_heads <= 0
            or self.d_ff <= 0
            or self.vocab_size <= 0
            or self.max_seq_len <= 0
            or self.norm_eps <= 0
            or self.rope_theta <= 0
        ):
            raise ValueError("dimensions, norm_eps, and rope_theta must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) % n_heads ({self.n_heads}) must equal 0")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) % n_kv_heads ({self.n_kv_heads}) must equal 0"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even")
        if self.sdpa_backend not in VALID_SDPA_BACKENDS:
            raise ValueError(f"invalid sdpa backend: {self.sdpa_backend!r}")

    def estimate_params(self) -> int:
        params: int = 0

        # Embeddings
        params += self.vocab_size * self.d_model
        if not self.tie_embeddings:
            params = params * 2

        # Per-Layer Attention
        w_q = self.d_model * self.d_model
        w_o = self.d_model * self.d_model
        w_k = self.d_model * self.n_kv_heads * self.head_dim
        w_v = self.d_model * self.n_kv_heads * self.head_dim
        if self.qk_norm:
            qk_norm = 2 * self.head_dim
        else:
            qk_norm = 0
        params += self.n_layers * (w_q + w_o + w_k + w_v + qk_norm)

        # Per-Layer SwiGLU MLP
        params += self.n_layers * (3 * self.d_model * self.d_ff)

        # Layer norms
        params += self.n_layers * (2 * self.d_model)
        params += self.d_model  # final norms

        return params

    @classmethod
    def sanity(cls) -> "ModelConfig":
        # 100,684,032 params, 64.0 aspect ratio
        return cls(d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, d_ff=2048, max_seq_len=1024)

    @classmethod
    def target(cls) -> "ModelConfig":
        # 466,682,112 params, 53.5 aspect ratio
        return cls(
            d_model=1280,
            n_layers=24,
            n_heads=20,
            n_kv_heads=4,
            d_ff=3584,
            max_seq_len=2048,
            rope_theta=100_000.0,
        )
