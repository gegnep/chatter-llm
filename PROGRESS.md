# Chatter LLM Progress Log

## Current Status

- **Active stage:** Stage 3 in progress (`sanity_base_v1` 5.0B + `sanity_mid_v1` 1.5B complete; pre-Target infra/shuffling prep done; ready for Target `466.7M` pretraining)
- **Next step:**
  1. Launch Target (`466.7M`, `T=2048`) Phase 1 Base (`53/42/5` FineWeb-Edu/DCLM/Twitch, `GBS=262,144`, `lr=3e-4`, open-ended WSD plateau, `14B-16B` tokens) with deterministic shard-order shuffling enabled.
  2. Branch Target Phase 2 Twitch Mid-Training (`28/22/50`, `1-sqrt` cooldown, `~2B` tokens) from Phase 1 `final.pt`, keeping total Twitch exposure around `~4` epochs.
  3. Inspect Target val curves/samples, update `PROGRESS.md` + `README.md`, and transition into Stage 4 (SFT + DPO/GRPO).

## Verified Environment Snapshot (`2026-12-21`)

- **Local repo:** `/home/pengeg/dev/chatter-llm` (NixOS workstation, local AMD RX 9070 XT `gfx1201`)
- **Runtime and sync:** Pure Nix `flake.nix` (`devShells.default` / `.#rocm` using cached `python313Packages.torchWithRocm` + `tensorboard`, plus `.#cpu` fallback) + `scripts/homelab-run.sh` (`rsync` to `~/dev/chatter-llm-sync`, mutable `data/`/`runs/`/`checkpoints/` + minimal 2-file `.flake/` isolated in `~/dev/chatter-llm-state` and symlinked back, `rocm-smi` check, `--sync-only`, and `--tmux <session>`)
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
- [x] `2026-12-25`: Stage 2: Pure-PyTorch `ChatterLM` decoder (`config`, `norm`, `rope`, `attention`, `mlp`, `model`), unit/GPU parity suite, and dual-R9700 `bf16` profiling completed.
- [ ] Stage 3: Base pretraining and Twitch mid-training runs completed.
- [ ] Stage 4: SFT and DPO/RL post-training completed.
- [ ] Stage 5: Evaluation suite and side-by-side arena against existing bot.

## Measured Baselines

| Metric | Value | Notes |
| --- | --- | --- |
| PyTorch + ROCm version | PyTorch `2.15.0` / HIP `7.2.53211` | Cached `nixos-unstable` `python313Packages.torchWithRocm` |
| Single-GPU `bf16` GEMM (`4096x4096`) | `129.3 TFLOPS` | GPU 0 R9700 (`gfx1201`); ~258 TFLOPS combined |
| Working SDPA backends (`gfx1201`) | All 3 pass fwd+bwd (`bf16`, causal) | Stage 0 MHA: `EFFICIENT` `1.31 ms` vs. `FLASH` `5.32 ms`; Stage 2 Target GQA (`B=4, T=2048, d=1280`): `FLASH + enable_gqa=True` (`dh=64`) `11.13 ms` beats `EFFICIENT + repeat_interleave` (`15.54 ms`) and `dh=128` (`11.71 ms`); `ModelConfig.sdpa_backend` defaulted to `"flash"` |
| Dual-GPU DDP all-reduce bandwidth | `8.77 GB/s` busbw (`30.6 ms` / 256 MiB) | RCCL over PCIe across GPU 0 and GPU 1; use `no_sync()` grad accum |
| Custom tokenizer (`chatter-32k`) | `3.85` / `3.75` B/tok (Twitch / raw), `4.25` B/tok (Web), `1.24` emote fert (`19/25` 1-tok) | Beats `gpt2-50k` (`3.06` raw, `2.52` fert, `1/25`) and `qwen3-151k` (`2.89` raw, `2.76` fert, `2/25`) with 4.6x smaller vocab than Qwen3 |
| Sanity model (`100.7M`, `T=1024`) | `112,038 tok/s` (`74.0 TFLOPS`, `28.6%` MFU, `2.48 hr/1B`) | 2x R9700 DDP + `torch.compile`, `B=32`, `18.48 GiB` alloc (`B=16`: `111,514 tok/s`, `10.09 GiB`); eager `B=16`: `71,562 tok/s`, `18.02 GiB` |
| Target model (`466.7M`, `T=2048`) | `32,393 tok/s` (`102.9 TFLOPS`, `39.8%` MFU, `8.58 hr/1B`) | 2x R9700 DDP + `torch.compile`, `B=8`, `28.11 GiB` alloc (zero activation checkpointing); eager max `B=4`: `18,096 tok/s`, `26.64 GiB` (`B=8` OOM) |
| Stage 3 shards (`chatter-32k`) | `18.4B` uint16 train tokens | `10.0B` FineWeb-Edu (`100` shards), `8.0B` DCLM (`80` shards), `411.5M` Twitch (`9` shards, `100` ch, `max_hype_ratio=0.20`); val: `10M` / `10M` / `14.8M` |
| Sanity Base (`sanity_base_v1`, `5.0B`) | `136,099 tok/s` (`34.77%` MFU, `10.46 GiB/GPU`) | `19,074` steps (`~10.4 hr`), `GBS=262,144`, `50/40/10`, `lr=6e-4` plateau, `+22%` over `grad_accum=1` via `ddp.no_sync()`; val: `fineweb_edu 3.1654` (ppl `23.7`), `dclm 3.3321` (ppl `28.0`), `twitch 2.4040` (ppl `11.1`) |
| Sanity Mid (`sanity_mid_v1`, `+1.5B -> 6.5B`) | `136,450 tok/s` (`34.86%` MFU, `10.46 GiB/GPU`) | `5,723` steps (`~3.13 hr`), `28/22/50`, `1-sqrt` cooldown `6e-4 -> 0`, max `grad_norm 0.46`; best val at final step `24,797`: `fineweb_edu 3.0509` (ppl `21.1`), `dclm 3.1788` (ppl `24.0`), `twitch 2.2180` (ppl `9.2`) |

## Session Log

- **2026-12-21:** Initialized repo meta-files (`AGENTS.md`, `ROADMAP.md`, `PROGRESS.md`, `.gitignore`) with zero code skeleton. Fact-checked initial handoff notes and verified `homelab` dual-R9700 hardware via SSH.
- **2026-12-21:** Brainstormed bot architecture (English-only general Twitch base -> post-trained persona, online+offline chat mix weighted conversational, window-local `u1`/`u2` IDs + `<|pause|>` + reserved `<|think|>`/`<|tool_call|>` slots). Built Stage 0 `flake.nix` + `scripts/homelab-run.sh` + `scripts/rocm_smoke_test.py` and verified all Stage 0 baselines on `homelab` dual R9700s (and local RX 9070 XT).
- **2026-12-21:** Completed Stage 1A: hand-wrote `ByteBPE` (`chatter/tokenizer/bpe.py`) with regex pre-tokenization, atomic special tokens, post-train registration guard, and JSON `save`/`load`; added `tests/test_bpe.py` (5/5 passing) and `pyproject.toml`.
- **2026-12-22:** Completed Stage 1B: built multi-channel JustLog + FineWeb ETL (`scripts/etl/`), trained `32,768` byte-level BPE tokenizer (`chatter/tokenizer/train_full.py` -> `artifacts/chatter_bpe_32k.json`) with 64 special/reserved slots, and benchmarked held-out compression and emote fertility (`chatter/tokenizer/eval_tokenizer.py`).
- **2026-12-23 to 2026-12-25:** Completed Stage 2: built and verified `chatter/model/` (`ModelConfig`, `RMSNorm`, `RotaryEmbedding`, `CausalSelfAttention` with QK-Norm and GQA, `SwiGLUMLP`, `TransformerBlock`, `ChatterLM` with weight tying and $1/\sqrt{2L}$ residual init) plus unit/GPU parity tests (`tests/test_config.py`, `test_norm.py`, `test_rope.py`, `test_attention.py`, `test_mlp.py`, `test_model.py`). Benchmarked real Target GQA shapes on `gfx1201` (`FLASH_ATTENTION` + native `enable_gqa=True` at `dh=64` beat `EFFICIENT_ATTENTION` + `repeat_interleave` and `dh=128`, flipping default `sdpa_backend` to `"flash"`). Built `scripts/profile_model.py` and profiled single/dual-GPU `bf16` throughput and VRAM on local RX 9070 XT and `homelab` 2x R9700 (`torch.compile` cut activation VRAM ~33-48% and unlocked Target `B=8` at `32.4k tok/s` / `39.8%` MFU).
- **2026-12-26 to 2026-12-27:** Built complete Stage 3 training stack (`chatter/train/`: `data.py` `uint16` `np.memmap` shards & resumable `MixedShardLoader`, `optim.py` decoupled `AdamW` + stateless `WSDSchedule`, `checkpoint.py` wrapper-clean atomic save/resume/branch, `sample.py` `generate()`, `trainer.py` `no_sync()` DDP loop + multi-domain eval + JSONL/TensorBoard logger) with `80/80` tests passing. Audited Stage 1B corpus, fixed `U+034F` bypass chars, custom bot templates, dangling `@uN` mentions, and `64%` hype skew (`max_hype_ratio=0.20`), expanded `channels.py` to `100` verified JustLog English channels, added `scripts/etl/shard_twitch.py` and `shard_web.py` (`FineWeb-Edu` + `DCLM`), added `tensorboard` to `flake.nix`, wired `scripts/train.py`, and added `--tmux` / `--sync-only` to `scripts/homelab-run.sh`. Started TensorBoard (`homelab:6006`) and shard download/tokenization on `homelab`.
- **2026-12-28 to 2026-12-29:** Completed `18.4B` shards and finished Sanity two-phase WSD runs on `homelab` (`sanity_base_v1` `5.0B` + `sanity_mid_v1` `1.5B` -> `6.5B` total, `136.1k-136.5k tok/s`, `34.8%` MFU, `10.46 GiB/GPU`, zero NaNs, all 3 domains hitting all-time best val at final step `24,797`: `fineweb_edu 3.0509` / `dclm 3.1788` / `twitch 2.2180`). Wrote `README.md` with combined training curves (`docs/assets/sanity_v1_curves.png`). Diagnosed unshuffled `FineWeb-Edu` `~250M`-token doc-length val staircase and `homelab` `87 GiB` `/nix/store` flake copy churn: migrated `data/` and `runs/` on `homelab` into `~/dev/chatter-llm-state` (with minimal `.flake/` in `scripts/homelab-run.sh`), added deterministic shard-order shuffling (`--no-shuffle-shards` opt-out) + startup per-domain epoch reporting + Target Phase 1 `53/42/5` default weights in `scripts/train.py`.
