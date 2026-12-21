# Chatter LLM Progress Log

## Current Status

- **Active stage:** Stage 0 (not started)
- **Next step:**
  1. Decide the PyTorch + ROCm runtime on `homelab` (Nix vs. Podman) and local-to-homelab code sync workflow.
  2. Write and run a minimal dual-R9700 smoke test (DDP all-reduce, `bf16` matmuls, SDPA forward/backward backend check, baseline throughput).

## Verified Environment Snapshot (`2026-12-21`)

- **Local repo:** `/home/pengeg/dev/chatter-llm` (NixOS workstation)
- **Training host:** `ssh homelab` (NixOS, Linux 7.3.1)
  - **GPUs:** 2x AMD Radeon AI PRO R9700 (`gfx1201`, ~31.86 GiB VRAM each); 1x Intel Arc A310 (non-ROCm)
  - **CPU / RAM:** AMD Ryzen 5 3600 (6C/12T), 62 GiB RAM, 31 GiB swap
  - **Free disk:** 386 GiB NVMe (`/` and `/home`), 1.7 TiB HDD (`/backup`)
  - **Active GPU service to watch:** `llama-swap.service` (~57 MiB VRAM/GPU when idle)
  - **Container runtime:** `podman` (existing `unsloth-studio-rocm` pattern)

## Milestones

- [x] `2026-12-21`: Repo tutor rules, fact-checked roadmap, progress tracker, and `.gitignore` created; `homelab` hardware verified.
- [ ] Stage 0: ROCm + PyTorch environment and dual-R9700 smoke test passing.
- [ ] Stage 1: Custom BPE tokenizer implemented and trained.
- [ ] Stage 2: Decoder-only Transformer modules built and verified.
- [ ] Stage 3: Base pretraining and Twitch mid-training runs completed.
- [ ] Stage 4: SFT and DPO/RL post-training completed.
- [ ] Stage 5: Evaluation suite and side-by-side arena against existing bot.

## Measured Baselines

| Metric | Value | Notes |
| --- | --- | --- |
| PyTorch + ROCm version | TBD | Set in Stage 0 |
| Working SDPA backends (`gfx1201`) | TBD | Forward + backward verified |
| Dual-GPU DDP all-reduce bandwidth | TBD | PCIe across GPU 0 and GPU 1 |
| Sanity model throughput (tok/s) | TBD | Measure before sizing 450M run |

## Session Log

- **2026-12-21:** Initialized repo meta-files (`AGENTS.md`, `ROADMAP.md`, `PROGRESS.md`, `.gitignore`) with zero code skeleton. Fact-checked initial handoff notes and verified `homelab` dual-R9700 hardware via SSH.
