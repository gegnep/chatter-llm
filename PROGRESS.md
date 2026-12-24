# Chatter LLM Progress Log

## Current Status

- **Active stage:** Stage 1 complete; ready for Stage 2 (Modern Decoder-Only Architecture in Pure PyTorch)
- **Next step:**
  1. Design and implement Stage 2 decoder components step-by-step in `chatter/model/`: `ModelConfig`, `RMSNorm`, `RoPE`, `GQA` (with QK-Norm and selectable SDPA backend), `SwiGLU` MLP, and full causal decoder stack with weight tying.
  2. Validate each module with shape tests, causal mask leak checks, gradient checks, and `bf16` VRAM/throughput profiling on local RX 9070 XT and `homelab`.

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
- [x] `2026-12-22`: Stage 1: Hand-written `ByteBPE` + production `32,768` Rust BPE tokenizer (`artifacts/chatter_bpe_32k.json`) trained and benchmarked against GPT-2 and Qwen3.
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
| Custom tokenizer (`chatter-32k`) | `3.85` / `3.75` B/tok (Twitch / raw), `4.25` B/tok (Web), `1.24` emote fert (`19/25` 1-tok) | Beats `gpt2-50k` (`3.06` raw, `2.52` fert, `1/25`) and `qwen3-151k` (`2.89` raw, `2.76` fert, `2/25`) with 4.6x smaller vocab than Qwen3 |
| Sanity model throughput (tok/s) | TBD | Measure in Stage 2/3 once decoder is built |

## Session Log

- **2026-12-21:** Initialized repo meta-files (`AGENTS.md`, `ROADMAP.md`, `PROGRESS.md`, `.gitignore`) with zero code skeleton. Fact-checked initial handoff notes and verified `homelab` dual-R9700 hardware via SSH.
- **2026-12-21:** Brainstormed bot architecture (English-only general Twitch base -> post-trained persona, online+offline chat mix weighted conversational, window-local `u1`/`u2` IDs + `<|pause|>` + reserved `<|think|>`/`<|tool_call|>` slots). Built Stage 0 `flake.nix` + `scripts/homelab-run.sh` + `scripts/rocm_smoke_test.py` and verified all Stage 0 baselines on `homelab` dual R9700s (and local RX 9070 XT).
- **2026-12-21:** Completed Stage 1A: hand-wrote `ByteBPE` (`chatter/tokenizer/bpe.py`) with regex pre-tokenization, atomic special tokens, post-train registration guard, and JSON `save`/`load`; added `tests/test_bpe.py` (5/5 passing) and `pyproject.toml`.
- **2026-12-22:** Completed Stage 1B: built multi-channel JustLog + FineWeb ETL (`scripts/etl/`), trained `32,768` byte-level BPE tokenizer (`chatter/tokenizer/train_full.py` -> `artifacts/chatter_bpe_32k.json`) with 64 special/reserved slots, and benchmarked held-out compression and emote fertility (`chatter/tokenizer/eval_tokenizer.py`).
