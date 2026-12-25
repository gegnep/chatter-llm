from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatter.model import ChatterLM, ModelConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="profile ChatterLM bf16 vram and throughput.")
    p.add_argument("--preset", choices=("sanity", "target"), default="sanity")
    p.add_argument("--batch-sizes", type=str, default="2,4,8,16")
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--backend", choices=("flash", "efficient", "math", "auto"), default=None)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--peak-tflops", type=float, default=129.3)
    return p.parse_args()


def run_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
) -> None:
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(x, targets=y)
    assert loss is not None
    loss.backward()
    opt.step()


def flops_per_token(cfg: ModelConfig, n_params: int, seq_len: int) -> float:
    # 6*N covers GEMMs (tied lm_head counted once, tok_emb lookup ~0 FLOPs)
    # 6*L*d_model*T covers causal attention Q@K^T and P@V (fwd + bwd)
    return 6.0 * (n_params + cfg.n_layers * cfg.d_model * seq_len)


def bench_batch_size(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    cfg: ModelConfig,
    n_params: int,
    batch_size: int,
    seq_len: int,
    warmup: int,
    iters: int,
    device: torch.device,
    world_size: int,
    peak_tflops: float,
) -> dict[str, float] | None:
    oom = False
    x = y = None
    try:
        x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
        y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

        for _ in range(warmup):
            run_step(model, opt, x, y)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        if world_size > 1:
            dist.barrier()

        t0 = time.perf_counter()
        for _ in range(iters):
            run_step(model, opt, x, y)
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) / iters

        alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        rsvd_gib = torch.cuda.max_memory_reserved(device) / (1024**3)
    except torch.cuda.OutOfMemoryError:
        oom = True
        dt = alloc_gib = rsvd_gib = 0.0
    finally:
        del x, y
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()

    if world_size > 1:
        flag = torch.tensor([1 if oom else 0], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        oom = bool(flag.item())

    if oom:
        return None

    tok_per_step = batch_size * seq_len * world_size
    tok_per_sec = tok_per_step / dt
    tflops = (tok_per_sec * flops_per_token(cfg, n_params, seq_len)) / 1e12
    mfu = (tflops / (peak_tflops * world_size)) * 100.0
    hr_per_1b = 1e9 / (tok_per_sec * 3600.0)

    return {
        "tok_step": float(tok_per_step),
        "ms": dt * 1e3,
        "tok_s": tok_per_sec,
        "tflops": tflops,
        "mfu": mfu,
        "alloc_gib": alloc_gib,
        "rsvd_gib": rsvd_gib,
        "hr_1b": hr_per_1b,
    }


def main() -> None:
    args = parse_args()
    batch_sizes = sorted(int(s.strip()) for s in args.batch_sizes.split(",") if s.strip())

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    assert torch.cuda.is_available(), "no gpu visible to pytorch"
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if world_size > 1:
        dist.init_process_group(backend="nccl")

    try:
        cfg = ModelConfig.sanity() if args.preset == "sanity" else ModelConfig.target()
        seq_len = args.seq_len if args.seq_len is not None else cfg.max_seq_len
        if seq_len > cfg.max_seq_len:
            cfg = replace(cfg, max_seq_len=seq_len)
        if args.backend is not None:
            cfg = replace(cfg, sdpa_backend=args.backend)

        torch.manual_seed(0)
        raw_model = ChatterLM(cfg).to(device)
        n_params = sum(p.numel() for p in raw_model.parameters())
        opt = torch.optim.AdamW(raw_model.parameters(), lr=3e-4)

        model: nn.Module = raw_model
        if world_size > 1:
            model = DDP(model, device_ids=[local_rank])
        if args.compile:
            model = torch.compile(model)

        if rank == 0:
            gpu_name = torch.cuda.get_device_properties(local_rank).name
            vram_gib = torch.cuda.get_device_properties(local_rank).total_memory / (1024**3)
            print(
                f"[Profile] preset={args.preset} | params={n_params:,} | T={seq_len} | "
                f"backend={cfg.sdpa_backend} | compile={args.compile} | "
                f"world_size={world_size}x {gpu_name} ({vram_gib:.2f} GiB)"
            )
            print(
                f"{'B':>3} | {'tok/step':>8} | {'ms/step':>8} | {'tok/s':>9} | "
                f"{'TFLOPS':>6} | {'MFU%':>5} | {'alloc':>7} | {'rsvd':>7} | {'hr/1B':>6}"
            )
            print("-" * 82)

        for b in batch_sizes:
            res = bench_batch_size(
                model,
                opt,
                cfg,
                n_params,
                b,
                seq_len,
                args.warmup,
                args.iters,
                device,
                world_size,
                args.peak_tflops,
            )
            if res is None:
                if rank == 0:
                    print(f"{b:>3} | OOM (stopping sweep)")
                break
            if rank == 0:
                print(
                    f"{b:>3} | {int(res['tok_step']):>8,} | {res['ms']:>8.2f} | "
                    f"{res['tok_s']:>9,.0f} | {res['tflops']:>6.1f} | {res['mfu']:>5.1f} | "
                    f"{res['alloc_gib']:>6.2f}G | {res['rsvd_gib']:>6.2f}G | {res['hr_1b']:>6.2f}"
                )
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
