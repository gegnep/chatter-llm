from pathlib import Path
from dataclasses import asdict, dataclass

import os
import torch
import torch.nn as nn

from chatter.train.data import MixedShardLoader


@dataclass(frozen=True)
class CheckpointState:
    step: int
    tokens_seen: int
    model_cfg: dict[str, object]


def unwrap_model(model: nn.Module) -> nn.Module:
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            model = model.module

    return model


def save_checkpoint(
    out_dir: Path,
    step: int,
    tokens_seen: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: MixedShardLoader | None = None,
    keep_last: int = 3,
    rank: int = 0,
    filename: str | None = None,
) -> Path | None:
    if step < 0 or tokens_seen < 0 or keep_last < 0:
        raise ValueError(
            f"expected step, tokens_seen, keep_last >= 0, got {step}, {tokens_seen}, {keep_last}"
        )

    if rank != 0:
        return None

    is_rolling = filename is None
    if filename is None:
        filename: str = f"step_{step:08d}.pt"

    path: Path = out_dir / filename

    raw = unwrap_model(model)
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model_cfg": asdict(raw.cfg),
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "loader": loader.state_dict() if loader is not None else None,
        "rng": {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        if is_rolling and keep_last > 0:
            rolling = sorted(out_dir.glob("step_*.pt"))
            for old in rolling[:-keep_last]:
                old.unlink(missing_ok=True)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    loader: MixedShardLoader | None = None,
    restore_rng: bool = True,
) -> CheckpointState:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    unwrap_model(model).load_state_dict(ckpt["model"])

    if optimizer is not None:
        if ckpt.get("optimizer") is None:
            raise ValueError(f"expected optimizer state_dict, got none")
        optimizer.load_state_dict(ckpt["optimizer"])

    if loader is not None:
        if ckpt.get("loader") is None:
            raise ValueError(f"expected loader state_dict, got none")
        loader.load_state_dict(ckpt["loader"])

    if restore_rng and ckpt.get("rng") is not None:
        torch.set_rng_state(ckpt["rng"]["torch_cpu"].cpu().to(torch.uint8))
        if torch.cuda.is_available() and ckpt["rng"].get("torch_cuda") is not None:
            torch.cuda.set_rng_state(ckpt["rng"]["torch_cuda"].cpu().to(torch.uint8))

    return CheckpointState(
        step=int(ckpt["step"]),
        tokens_seen=int(ckpt["tokens_seen"]),
        model_cfg=dict(ckpt["model_cfg"]),
    )
