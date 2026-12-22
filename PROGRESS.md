# Chatter LLM Progress Log

## Current Status

- **Active stage:** Stage 1 (Phase 1A complete; starting Phase 1B: real Twitch tokenizer and data cleaning)
- **Next step:**
  1. Pull and inspect a real sample of Twitch chat logs to finalize cleaning rules, chat-window serialization (`<|meta|>`, `u1`/`u2`, `<|pause|>`), reserved special tokens, and vocab size (`V`).
  2. Train the full-scale tokenizer on a web + Twitch chat blend and measure emote fertility and compression.

## Verified Environment Snapshot (`2026-12-21`)

- **Local repo:** `/home/pengeg/dev/chatter-llm` (NixOS workstation, local AMD RX 9070 XT `gfx1201`)
- **Runtime and sync:** Pure Nix `flake.nix` (`devShells.default` / `.#rocm` using cached `python313Packages.torchWithRocm`, plus `.#cpu` fallback) + `scripts/homelab-run.sh` (`rsync` + SSH into `nix develop path:.#rocm` with `rocm-smi` VRAM check)
- **Training host:** `ssh homelab` (NixOS, Linux 7.3.1)
  - **GPUs:** 2x AMD Radeon AI PRO R9700 (`gfx1201`, ~31.86 GiB VRAM each); 1x Intel Arc A310 (non-ROCm)
  - **CPU / RAM:** AMD Ryzen 5 3600 (6C/12T), 62 GiB RAM, 31 GiB swap
  - **Free disk:** 386 GiB NVMe (`/` and `/home`), 1.7 TiB HDD (`/backup`)
  - **Active GPU service to watch:** `llama-swap.service` (~57 MiB VRAM/GPU when idle)
  - **Container runtime:** `podman` (not needed for PyTorch; pure Nix `torchWithRocm` works natively on `gfx1201`)

## Milestones

- [x] `2026-12-21`: Repo tutor rules, fact-checked roadmap, progress tracker, and `.gitignore` created; `homelab` hardware verified.
- [x] `2026-12-21`: Stage 0: Pure Nix ROCm + PyTorch environment (`flake.nix` + `scripts/homelab-run.sh`) and dual-R9700 smoke test passing.
- [ ] Stage 1: Custom BPE tokenizer implemented and trained.
- [ ] Stage 2: Decoder-only Transformer modules built and verified.
- [ ] Stage 3: Base pretraining and Twitch mid-training runs completed.
- [ ] Stage 4: SFT and DPO/RL post-training completed.
- [ ] Stage 5: Evaluation suite and side-by-side arena against existing bot.

## Measured Baselines

| Metric | Value | Notes |
| --- | --- | --- |
| PyTorch + ROCm version | PyTorch `2.15.0` / HIP `7.2.53211` | Cached `nixos-unstable` `python313Packages.torchWithRocm` |
| Single-GPU `bf16` GEMM (`4096x4096`) | `129.3 TFLOPS` | GPU 0 R9700 (`gfx1201`); ~258 TFLOPS combined |
| Working SDPA backends (`gfx1201`) | All 3 pass fwd+bwd (`bf16`, causal) | `EFFICIENT_ATTENTION` `1.31 ms` (4.1x faster than `FLASH_ATTENTION` `5.32 ms`; `MATH` `24.47 ms`) |
| Dual-GPU DDP all-reduce bandwidth | `8.77 GB/s` busbw (`30.6 ms` / 256 MiB) | RCCL over PCIe across GPU 0 and GPU 1; use `no_sync()` grad accum |
| Sanity model throughput (tok/s) | TBD | Measure in Stage 2/3 once decoder is built |

## Session Log

- **2026-12-21:** Initialized repo meta-files (`AGENTS.md`, `ROADMAP.md`, `PROGRESS.md`, `.gitignore`) with zero code skeleton. Fact-checked initial handoff notes and verified `homelab` dual-R9700 hardware via SSH.
- **2026-12-21:** Brainstormed bot architecture (English-only general Twitch base -> post-trained persona, online+offline chat mix weighted conversational, window-local `u1`/`u2` IDs + `<|pause|>` + reserved `<|think|>`/`<|tool_call|>` slots). Built Stage 0 `flake.nix` + `scripts/homelab-run.sh` + `scripts/rocm_smoke_test.py` and verified all Stage 0 baselines on `homelab` dual R9700s (and local RX 9070 XT).
- **2026-12-21:** Completed Stage 1A: hand-wrote `ByteBPE` (`chatter/tokenizer/bpe.py`) with regex pre-tokenization, atomic special tokens, post-train registration guard, and JSON `save`/`load`; added `tests/test_bpe.py` (5/5 passing) and `pyproject.toml`.
