from dataclasses import asdict, dataclass
from pathlib import Path

import json
import contextlib
import time
import math
import torch
import torch.nn as nn
import torch.distributed as dist

from chatter.model import ModelConfig
from chatter.train.data import MixedShardLoader, ShardStream
from chatter.train.checkpoint import CheckpointState, save_checkpoint, unwrap_model
from chatter.train.optim import WSDSchedule, set_lr


@dataclass(frozen=True)
class TrainConfig:
    grad_accum: int = 1
    max_steps: int = 1000
    max_grad_norm: float = 1.0
    log_every: int = 10
    eval_every: int = 100
    eval_batches: int = 20
    ckpt_every: int = 500
    keep_last: int = 3
    out_dir: Path = Path("runs/default")
    peak_tflops: float = 129.3
    use_amp: bool = True

    def __post_init__(self) -> None:
        if self.grad_accum <= 0:
            raise ValueError(f"expected grad_accum > 0, got {self.grad_accum}")
        if self.max_steps <= 0:
            raise ValueError(f"expected max_steps > 0, got {self.max_steps}")
        if not (math.isfinite(self.max_grad_norm) and self.max_grad_norm > 0.0):
            raise ValueError(f"expected finite max_grad_norm > 0, got {self.max_grad_norm}")
        if self.log_every <= 0:
            raise ValueError(f"expected log_every > 0, got {self.log_every}")
        if self.eval_every < 0:
            raise ValueError(f"expected eval_every >= 0, got {self.eval_every}")
        if self.eval_every > 0 and self.eval_batches <= 0:
            raise ValueError(f"expected eval_batches > 0, got {self.eval_batches}")
        if self.ckpt_every < 0:
            raise ValueError(f"expected ckpt_every >= 0, got {self.ckpt_every}")
        if self.keep_last < 0:
            raise ValueError(f"expected keep_last >= 0, got {self.keep_last}")
        if not (math.isfinite(self.peak_tflops) and self.peak_tflops > 0):
            raise ValueError(f"expected finite peak_tflops > 0, got {self.peak_tflops}")


@dataclass(frozen=True)
class StepMetrics:
    step: int
    tokens_seen: int
    loss: float
    grad_norm: float
    lr: float
    dt_sec: float
    tok_per_sec: float
    mfu: float


def flops_per_token(cfg: ModelConfig, n_params: int, seq_len: int) -> float:
    return 6.0 * (n_params + cfg.n_layers * cfg.d_model * seq_len)


def _to_device(
    x: torch.Tensor, y: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if device.type == "cuda":
        if x.device.type == "cpu":
            x = x.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device, non_blocking=True)
        if y.device.type == "cpu":
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            y = y.to(device, non_blocking=True)
        return x, y
    else:
        return x.to(device), y.to(device)


def _autocast_ctx(device: torch.device, use_amp: bool) -> contextlib.AbstractContextManager:
    if use_amp and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        return contextlib.nullcontext()


class MetricsLogger:
    def __init__(self, out_dir: Path, rank: int = 0) -> None:
        self.enabled = rank == 0
        self._metrics_f = None
        self._samples_f = None
        self._tb = None

        if not self.enabled:
            return

        out_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
        self._samples_f = (out_dir / "samples.jsonl").open("a", encoding="utf-8")

        try:
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(log_dir=str(out_dir / "tb"))
        except ImportError:
            self._tb = None

    def _write_jsonl(self, f, record: dict[str, object]) -> None:
        f.write(json.dumps(record) + "\n")
        f.flush()

    def log_train(self, m: StepMetrics, vram_gib: float | None = None) -> None:
        if not self.enabled or self._metrics_f is None:
            return

        record = {"type": "train", **asdict(m)}
        if vram_gib is not None:
            record["vram_gib"] = vram_gib

        self._write_jsonl(self._metrics_f, record=record)

        if self._tb is not None:
            self._tb.add_scalar("train/loss", m.loss, global_step=m.step)
            self._tb.add_scalar("train/lr", m.lr, global_step=m.step)
            self._tb.add_scalar("train/grad_norm", m.grad_norm, global_step=m.step)
            self._tb.add_scalar("perf/tok_s", m.tok_per_sec, global_step=m.step)
            self._tb.add_scalar("perf/mfu", m.mfu, global_step=m.step)
            if vram_gib is not None:
                self._tb.add_scalar("perf/vram_gib", vram_gib, global_step=m.step)

    def log_eval(self, step: int, tokens_seen: int, val_losses: dict[str, float]) -> None:
        if not self.enabled or self._metrics_f is None:
            return

        val = {
            domain: {"loss": loss, "ppl": math.exp(min(loss, 20.0))}
            for domain, loss in val_losses.items()
        }
        self._write_jsonl(
            self._metrics_f,
            {"type": "eval", "step": step, "tokens_seen": tokens_seen, "val": val},
        )
        if self._tb is not None:
            for domain, entry in val.items():
                self._tb.add_scalar(f"val/{domain}_loss", entry["loss"], global_step=step)
                self._tb.add_scalar(f"val/{domain}_ppl", entry["ppl"], global_step=step)

    def log_samples(self, step: int, tokens_seen: int, samples: list[tuple[str, str]]) -> None:
        if not self.enabled or self._samples_f is None:
            return

        self._write_jsonl(
            self._samples_f,
            {
                "step": step,
                "tokens_seen": tokens_seen,
                "samples": [{"prompt": p, "completion": c} for p, c in samples],
            },
        )
        if self._tb is not None:
            for i, (prompt, completion) in enumerate(samples):
                self._tb.add_text(f"sample/{i}", f"{prompt}{completion}", global_step=step)

    def close(self) -> None:
        if self._metrics_f is not None:
            self._metrics_f.close()
            self._metrics_f = None
        if self._samples_f is not None:
            self._samples_f.close()
            self._samples_f = None
        if self._tb is not None:
            self._tb.close()
            self._tb = None


def train_step(
    train_model,
    raw_model,
    ddp_model,
    optimizer,
    loader,
    grad_accum,
    max_grad_norm,
    device,
    world_size=1,
    use_amp=True,
) -> tuple[float, float]:
    if grad_accum <= 0:
        raise ValueError(f"expected grad_accum > 0, got {grad_accum}")

    optimizer.zero_grad(set_to_none=True)
    loss_accum = torch.zeros((), device=device, dtype=torch.float32)

    for micro in range(grad_accum):
        x, y = loader.next_batch()
        x, y = _to_device(x, y, device)
        sync_ctx = (
            ddp_model.no_sync()
            if (ddp_model is not None and micro < grad_accum - 1)
            else contextlib.nullcontext()
        )
        with sync_ctx:
            with _autocast_ctx(device, use_amp):
                _, loss = train_model(x, targets=y)
                assert loss is not None
                scaled_loss = loss / grad_accum
            loss_accum += loss.detach().float() / grad_accum
            scaled_loss.backward()
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_grad_norm)
    optimizer.step()
    return (float(loss_accum.item()), float(grad_norm.item()))


def evaluate_stream(
    raw_model,
    stream: ShardStream,
    batch_size: int,
    num_batches: int,
    device: torch.device,
    world_size: int = 1,
    use_amp: bool = True,
) -> float:
    if batch_size <= 0:
        raise ValueError(f"expected batch_size > 0, got {batch_size}")
    if num_batches <= 0:
        raise ValueError(f"expected num_batches > 0, got {num_batches}")

    was_training = raw_model.training
    raw_model.eval()
    stream.load_state_dict({"shard_idx": 0, "pos": 0, "epoch": 0})
    total_loss = torch.zeros((), device=device, dtype=torch.float32)

    with torch.inference_mode():
        try:
            for _ in range(num_batches):
                x, y = _to_device(*stream.next_batch(batch_size), device)
                with _autocast_ctx(device, use_amp):
                    _, loss = raw_model(x, targets=y)
                    assert loss is not None
                    total_loss += loss.detach().float()
        finally:
            raw_model.train(was_training)

        avg_loss = total_loss / num_batches
        if world_size > 1 and dist.is_initialized():
            dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
    return float(avg_loss.item())


def run_training(
    cfg,
    train_model,
    optimizer,
    schedule,
    train_loader,
    device,
    ddp_model=None,
    val_streams=None,
    sample_fn=None,
    start_step=0,
    start_tokens=0,
    rank=0,
    world_size=1,
) -> CheckpointState:
    if start_step < 0:
        raise ValueError(f"expected start_step >= 0, got {start_step}")
    if start_tokens < 0:
        raise ValueError(f"expected start_tokens >= 0, got {start_tokens}")
    raw_model = unwrap_model(train_model)
    n_params = sum(p.numel() for p in raw_model.parameters())
    seq_len = next(iter(train_loader.streams.values())).seq_len
    batch_size = train_loader.batch_size
    tokens_per_step = batch_size * seq_len * world_size * cfg.grad_accum
    fpt = flops_per_token(raw_model.cfg, n_params, seq_len)
    tokens_seen = start_tokens
    logger = MetricsLogger(cfg.out_dir, rank=rank)

    try:
        raw_model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_win = time.perf_counter()
        win_steps = 0

        for step in range(start_step, cfg.max_steps):
            lr = schedule.lr_at(step)
            set_lr(optimizer, lr)

            loss, grad_norm = train_step(
                train_model=train_model,
                raw_model=raw_model,
                ddp_model=ddp_model,
                optimizer=optimizer,
                loader=train_loader,
                grad_accum=cfg.grad_accum,
                max_grad_norm=cfg.max_grad_norm,
                device=device,
                world_size=world_size,
                use_amp=cfg.use_amp,
            )

            completed = step + 1
            tokens_seen += tokens_per_step
            win_steps += 1

            if completed % cfg.log_every == 0 or completed == cfg.max_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt = max(time.perf_counter() - t_win, 1e-9) / win_steps
                tok_s = tokens_per_step / dt
                mfu = ((tok_s * fpt) / 1e12) / (cfg.peak_tflops * world_size) * 100.0
                vram_gib = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else None
                )
                metrics = StepMetrics(
                    step=completed,
                    loss=loss,
                    tokens_seen=tokens_seen,
                    grad_norm=grad_norm,
                    lr=lr,
                    dt_sec=dt,
                    tok_per_sec=tok_s,
                    mfu=mfu,
                )
                logger.log_train(metrics, vram_gib=vram_gib)
                if rank == 0:
                    print(
                        f"step {completed:6d}/{cfg.max_steps} | tok {tokens_seen:,} | "
                        f"loss {loss:.4f} | gnorm {grad_norm:.2f} | lr {lr:.2e} | "
                        f"{tok_s:,.0f} tok/s | MFU {mfu:.1f}%"
                    )
                t_win = time.perf_counter()
                win_steps = 0

            if cfg.eval_every > 0 and (
                completed % cfg.eval_every == 0 or completed == cfg.max_steps
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_pause = time.perf_counter()
                if val_streams is not None:
                    val_losses: dict[str, float] = {}
                    for name, stream in sorted(val_streams.items()):
                        val_losses[name] = evaluate_stream(
                            raw_model=raw_model,
                            stream=stream,
                            batch_size=batch_size,
                            num_batches=cfg.eval_batches,
                            device=device,
                            world_size=world_size,
                            use_amp=cfg.use_amp,
                        )
                    logger.log_eval(completed, tokens_seen, val_losses)
                    if rank == 0:
                        val_str = " | ".join(
                            f"{k} {v:.4f} (ppl {math.exp(min(v, 20.0)):.1f})"
                            for k, v in val_losses.items()
                        )
                        print(f"  [val step {completed}] {val_str}")
                if sample_fn is not None and rank == 0:
                    logger.log_samples(completed, tokens_seen, sample_fn(raw_model))
                if world_size > 1 and dist.is_initialized():
                    dist.barrier()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_win += time.perf_counter() - t_pause

            if cfg.ckpt_every > 0 and (
                completed % cfg.ckpt_every == 0 or completed == cfg.max_steps
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_pause = time.perf_counter()
                save_checkpoint(
                    cfg.out_dir / "checkpoints",
                    step=completed,
                    tokens_seen=tokens_seen,
                    model=train_model,
                    optimizer=optimizer,
                    loader=train_loader,
                    keep_last=cfg.keep_last,
                    rank=rank,
                )
                if world_size > 1 and dist.is_initialized():
                    dist.barrier()
                t_win += time.perf_counter() - t_pause
    finally:
        logger.close()

    return CheckpointState(
        step=max(start_step, cfg.max_steps),
        tokens_seen=tokens_seen,
        model_cfg=asdict(raw_model.cfg),
    )
