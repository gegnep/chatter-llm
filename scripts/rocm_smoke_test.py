"""Stage 0 hardware smoke test for ROCm (gfx1201): bf16 GEMM, SDPA backends, and dual-GPU RCCL.

Run single-GPU (e.g. local RX 9070 XT):
    python scripts/rocm_smoke_test.py

Run dual-GPU DDP (homelab 2x R9700):
    ./scripts/homelab-run.sh torchrun --standalone --nproc_per_node=2 scripts/rocm_smoke_test.py
"""

from __future__ import annotations

import os
import time
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def bench_bf16_gemm(device: torch.device, n: int = 4096, iters: int = 40) -> float:
    """Measure sustained bf16 matmul throughput in TFLOPS."""
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    for _ in range(10):
        _ = a @ b
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    torch.cuda.synchronize(device)
    dt = (time.perf_counter() - t0) / iters

    flops = 2.0 * n * n * n
    return flops / dt / 1e12


def test_sdpa_backends(device: torch.device) -> None:
    """Verify causal SDPA forward + backward across all PyTorch backends in bf16."""
    B, H, T, D = 4, 16, 1024, 64
    torch.manual_seed(0)
    q0 = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16)
    k0 = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16)
    v0 = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16)

    # Reference pass in MATH backend (FP32 cast for ground truth comparison)
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(q0.float(), k0.float(), v0.float(), is_causal=True)

    backends = [
        ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
        ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
        ("MATH", SDPBackend.MATH),
    ]

    print(f"\n[SDPA] shape=(B={B}, H={H}, T={T}, D={D}) bf16 causal fwd+bwd:")
    for name, backend in backends:
        try:
            q = q0.clone().detach().requires_grad_(True)
            k = k0.clone().detach().requires_grad_(True)
            v = v0.clone().detach().requires_grad_(True)

            # Warmup + correctness
            with sdpa_kernel(backend):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                loss = out.float().pow(2).mean()
                loss.backward()
            torch.cuda.synchronize(device)

            has_nan = (
                torch.isnan(out).any()
                or torch.isnan(q.grad).any()
                or torch.isnan(k.grad).any()
                or torch.isnan(v.grad).any()
            )
            max_err = (out.float() - ref).abs().max().item()

            # Timed loop
            iters = 20
            t0 = time.perf_counter()
            for _ in range(iters):
                q.grad = k.grad = v.grad = None
                with sdpa_kernel(backend):
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    out.sum().backward()
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) / iters * 1e3

            status = "FAIL (NaN)" if has_nan else "OK"
            print(f"  - {name:20s}: {status:4s} | {ms:6.2f} ms/step | max_err vs fp32={max_err:.4f}")
        except Exception as exc:
            msg = str(exc).splitlines()[0][:90]
            print(f"  - {name:20s}: UNSUPPORTED ({msg})")


def test_ddp_allreduce(rank: int, world_size: int, device: torch.device) -> None:
    """Verify RCCL all_reduce correctness and measure effective PCIe bus bandwidth."""
    # Correctness check: rank 0 has 1.0, rank 1 has 2.0 -> sum should equal world_size*(world_size+1)/2
    check = torch.full((1024,), float(rank + 1), device=device, dtype=torch.float32)
    dist.all_reduce(check, op=dist.ReduceOp.SUM)
    expected = world_size * (world_size + 1) / 2.0
    assert torch.allclose(check, torch.full_like(check, expected)), (
        f"Rank {rank}: all_reduce mismatch ({check[0].item()} != {expected})"
    )

    if rank == 0:
        print(f"\n[RCCL DDP] world_size={world_size} backend={dist.get_backend()} correctness=OK")

    for size_mb in (64, 256):
        numel = (size_mb * 1024 * 1024) // 2  # bf16 = 2 bytes
        buf = torch.ones(numel, device=device, dtype=torch.bfloat16)

        for _ in range(5):
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize(device)
        dist.barrier()

        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) / iters

        # Ring all-reduce bus bandwidth formula: 2 * (N-1)/N * bytes / time
        size_bytes = numel * 2
        algbw_gbps = (size_bytes / dt) / 1e9
        busbw_gbps = algbw_gbps * (2.0 * (world_size - 1) / world_size)
        if rank == 0:
            print(
                f"  - {size_mb:3d} MiB bf16 all_reduce: {dt * 1e3:6.2f} ms | "
                f"algbw={algbw_gbps:5.2f} GB/s | busbw={busbw_gbps:5.2f} GB/s"
            )


def main() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    assert torch.cuda.is_available(), "No ROCm/CUDA GPU visible to PyTorch"
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if world_size > 1:
        dist.init_process_group(backend="nccl")

    if rank == 0:
        print(f"[Env] PyTorch {torch.__version__} | HIP {torch.version.hip} | visible GPUs={torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            vram_gib = props.total_memory / (1024**3)
            print(f"  - GPU[{i}]: {props.name} | arch={props.gcnArchName} | VRAM={vram_gib:.2f} GiB")

        tflops = bench_bf16_gemm(device)
        print(f"\n[Compute] 4096x4096 bf16 GEMM (GPU 0): {tflops:.1f} TFLOPS")
        test_sdpa_backends(device)

    if world_size > 1:
        dist.barrier()
        test_ddp_allreduce(rank, world_size, device)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
