import math
from dataclasses import dataclass

import torch
from torch import nn

VALID_DECAY_TYPES = ("1-sqrt", "cosine", "linear")


@dataclass(frozen=True)
class WSDSchedule:
    peak_lr: float
    warmup_steps: int
    decay_start_step: int | None = None
    decay_steps: int = 0
    min_lr: float = 0.0
    decay_type: str = "1-sqrt"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.peak_lr) and self.peak_lr > 0):
            raise ValueError(f"expected peak_lr finite and > 0, got {self.peak_lr}")
        if not (math.isfinite(self.min_lr) and 0.0 <= self.min_lr <= self.peak_lr):
            raise ValueError(
                f"expected 0.0 <= min_lr <= peak_lr, got 0.0 <= {self.min_lr} <= {self.peak_lr}"
            )
        if self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError(
                f"expected warmup_steps, decay_steps >= 0, got {self.warmup_steps}, {self.decay_steps}"
            )
        if self.decay_type not in VALID_DECAY_TYPES:
            raise ValueError(
                f"expected one of {VALID_DECAY_TYPES} for decay_type, got {self.decay_type}"
            )
        if self.decay_start_step is not None:
            if not self.decay_start_step >= self.warmup_steps:
                raise ValueError(
                    f"expected decay_start_step >= warmup_steps, got {self.decay_start_step} >= {self.warmup_steps}"
                )
            if self.decay_steps <= 0:
                raise ValueError(f"expected decay_steps > 0, got {self.decay_steps}")

    def lr_at(self, step: int) -> float:
        if step < 0:
            raise ValueError(f"expected step >= 0, got {step}")

        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps

        if self.decay_start_step is None or step < self.decay_start_step:
            return self.peak_lr

        u = min(1.0, (step - self.decay_start_step) / self.decay_steps)
        factor = 0.0
        match self.decay_type:
            case "1-sqrt":
                factor = 1.0 - math.sqrt(u)
            case "cosine":
                factor = 0.5 * (1.0 + math.cos(math.pi * u))
            case "linear":
                factor = 1.0 - u
        return self.min_lr + (self.peak_lr - self.min_lr) * factor


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool | None = None,
) -> torch.optim.AdamW:
    if not (math.isfinite(lr) and lr > 0):
        raise ValueError(f"expected finite lr > 0, got {lr}")
    if not (math.isfinite(weight_decay) and weight_decay >= 0):
        raise ValueError(f"expected finite weight_decay >= 0, got {weight_decay}")
    b1, b2 = betas
    if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
        raise ValueError(f"expected 0.0 <= betas < 1.0, got {b1}, {b2}")
    if not (math.isfinite(eps) and eps > 0):
        raise ValueError(f"expected finite eps > 0, got {eps}")

    decay_params = []
    no_decay_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue

        if p.ndim >= 2:
            decay_params.append(p)
            continue

        if p.ndim < 2:
            no_decay_params.append(p)
            continue
    if len(decay_params) == 0 and len(no_decay_params) == 0:
        raise ValueError(
            f"expected params in decay and no_decay, got {len(decay_params)}, {len(no_decay_params)}"
        )

    param_groups: list[dict[str, object]] = []
    if len(decay_params) != 0:
        param_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if len(no_decay_params) != 0:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    use_fused = all(p.is_cuda for p in decay_params + no_decay_params) if fused is None else fused

    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps, fused=use_fused)


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    if not (math.isfinite(lr) and lr >= 0):
        raise ValueError(f"expected finite lr >= 0, got {lr}")

    for group in optimizer.param_groups:
        group["lr"] = lr
