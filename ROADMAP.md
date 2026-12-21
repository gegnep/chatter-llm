# Chatter LLM Learning Roadmap

Working blueprint for building a custom Twitch chatter LLM from scratch. Treat this as a living plan: verify assumptions against real measurements on `homelab` and adjust as each stage informs the next.

## Verified Hardware Constraints (`homelab`)

Checked via `ssh homelab` on `2026-12-21`:

- **OS:** NixOS (`Linux 7.3.1`, x86_64), Tailscale SSH (`ssh homelab`).
- **GPUs:** 2x AMD Radeon AI PRO R9700 (`gfx1201`, Navi 48 / RDNA 4, PCI `0000:13:00.0` and `0000:16:00.0`), ~31.86 GiB VRAM each (~63.7 GiB total). An Intel Arc A310 (`05:00.0`) is also installed (non-ROCm).
- **CPU and RAM:** AMD Ryzen 5 3600 (6 cores / 12 threads), 62 GiB RAM, 31 GiB swap.
- **Storage:** 386 GiB free on NVMe (`/`, `/home`, `/var/lib/models`, `/var/lib/unsloth`); 1.7 TiB free on `/backup`.
- **Existing ML tooling:** System `rocm-smi`, `rocminfo`, `nix`, and `podman`. `llama-swap.service` is active on demand (verify VRAM is idle before training). `podman-unsloth.service` / `unsloth-studio-rocm` shows an existing ROCm container pattern on the host.

### Practical Hardware Guardrails

- **Precision:** Train in `bfloat16` with FP32 master weights and AdamW states. Although `gfx1201` has hardware FP8 (`float8_e4m3fn`), sticking to `bf16` avoids FP8 scaling complexity while learning.
- **SDPA kernel verification:** Test PyTorch `F.scaled_dot_product_attention` forward and backward passes across backends (`FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `MATH`) on `gfx1201` before relying on fused attention kernels.
- **Full VRAM accounting under DDP:** DDP replicates weights, gradients, and FP32 AdamW states on each GPU (~16 bytes/param static state: ~2.4 GiB at 150M params, ~7.2 GiB at 450M params). Real VRAM usage adds activations and the `[B, T, V]` logits tensor, which can easily double or triple static memory depending on microbatch size, sequence length, and vocab size.
- **CPU and RAM feeding:** Pre-tokenize datasets offline into memory-mapped shards (`np.memmap`) so the 6-core Ryzen 5 3600 and 62 GiB RAM do not bottleneck dual-GPU training or duplicate buffers across DDP ranks.

## Working Model Scale Targets

Calibrate exact token budgets after measuring real tok/s on dual R9700s in Stage 0:

- **Sanity baseline:** ~50M-150M params, short token run (~500M-3B tokens) to validate tokenizer behavior, loss curves, DDP scaling, and throughput.
- **Target dense model:** ~300M-600M params (around 450M), trained on ~9B-15B+ tokens depending on measured wall-clock throughput (450M params x 10B tokens is ~$2.7 \times 10^{19}$ FLOPs).

## Pipeline Stages

### Stage 0: Environment and ROCm Smoke Test

- Choose the PyTorch + ROCm runtime on `homelab` (Nix `flake.nix` devShell vs. Podman ROCm container) and the code sync workflow between the local workstation and `homelab`.
- Write and run a minimal dual-GPU smoke test: DDP/RCCL all-reduce across both R9700s, `bf16` matmuls, SDPA forward/backward backend check, and baseline PCIe/compute throughput.

### Stage 1: Custom Byte-Level BPE Tokenizer

- Implement a pure-Python byte-level BPE trainer on a small text slice to understand merge mechanics, pre-tokenization, and special tokens.
- Decide vocab size and emote representation (7TV/BTTV/FFZ channel emotes as atomic tokens vs. learned merges).
- Train the full tokenizer (using a fast Rust-backed trainer if needed on multi-GB text) and measure fertility and compression on Twitch chat vs. web text.

### Stage 2: Modern Decoder-Only Architecture (Pure PyTorch)

- Build a clean Llama/Gemma/Qwen-style dense decoder component by component:
  - RMSNorm and QK-Norm (for attention logit stability during pretraining)
  - Rotary Positional Embeddings (RoPE)
  - Grouped-Query Attention (GQA) with selectable SDPA backend
  - SwiGLU MLP
  - Full decoder stack, weight tying, and initialization scheme
- Validate each module with shape tests, causal mask leak checks, gradient checks, and VRAM/throughput profiling.

### Stage 3: Two-Phase Pretraining (Base and Mid-Training)

- Build the streaming shard pipeline (`np.memmap` token shards from cleaned web text and Twitch logs).
- Implement the DDP pretraining loop: gradient accumulation, cosine or WSD learning rate schedule, gradient clipping, checkpointing, and metric logging.
- **Base pretraining:** Clean web text blended with informal/conversational text so the base model learns grammar and world knowledge without becoming overly textbook-toned.
- **Mid-training / annealing:** LR decay phase mixing clean text with chronological Twitch chat logs plus stream metadata (game category, events, timestamps).

### Stage 4: Post-Training (SFT and Alignment)

- **SFT:** Multi-turn chat windows (`[Chat Context] -> [Target Bot Reply]`) with loss masked to target reply tokens.
- **Preference tuning (DPO):** Static `chosen`/`rejected` pairs targeting comedic timing, persona consistency, emote accuracy, and anti-spam.
- **Online RL (GRPO, optional stage):** Experiment with verifiable rule-based rewards (length, repetition, valid emotes) and study reward hacking trade-offs before considering slower LLM-judge rewards.

### Stage 5: Evaluation and Arena

- Track quantitative metrics across stages: held-out web and chat perplexity, emote fertility, repetition rate, and inference latency.
- Build a side-by-side interactive chat arena comparing the from-scratch model against the existing fine-tuned Twitch bot.

## Bot Design Decisions (Stage 0 Brainstorm)

Captured from initial design discussion; revisit as real data and evals come in:

- **Base -> persona split:** Pretrain and mid-train an **English-only** general Twitch chatter base model across broad channels, then post-train (SFT/DPO) into a specific channel or persona targeting contextual relevance (beating the existing bot's ~50/50 off-topic rate).
- **Chat mix:** Blend active online and offline chats (offline chats are high-value self-contained chatter-to-chatter text) across larger streamers and smaller conversational channels, weighted toward conversational chat so emote spam does not collapse generation into repetition loops.
- **Chat window serialization:** Prepend lightweight metadata (`category`, `title`, channel pace/size; no 1,000-emote header dump) and rewrite raw usernames to window-local IDs (`u1`, `u2`, `mod1`, `broadcaster`) with matching `@u1` mentions plus `<|pause|>` time-gap markers for inactivity chime-ins.
- **Reserved special tokens:** Bake core chat tags (`<|meta|>`, `<|chat|>`, `<|msg|>`, `<|end|>`, `<|pause|>`) plus future experiment tags (`<|think|>`, `</|think|>`, `<|tool_call|>`, `</|tool_call|>`, `<|tool_result|>`, `</|tool_result|>`) and ~32-64 `<|reserved_N|>` slots into the Stage 1 tokenizer so `V` stays a clean multiple of 64/128 (e.g., `32,768`).
- **Deferred future experiments:** Vision adapter, micro-thought reasoning (`10-20` tokens) / single-tool calling in Stage 4, and looped/recurrent-depth transformers.

## Open Design Decisions

Settle these when reaching their respective stages rather than guessing upfront:

- **Homelab runtime and sync:** Starting with pure Nix `flake.nix` (`devShells.default` CPU + `devShells.rocm` with cached `torchWithRocm`) plus `scripts/homelab-run.sh` (`rsync` + SSH into `nix develop path:.#rocm`). Fallback to `uv` + official `rocm7.2` wheels if nixpkgs `torchWithRocm` lacks `gfx1201` kernels.
- **Vocab size:** Likely 16k-32k rather than 48k at 100M-450M scale (a 48k tied embedding table at `d_model = 1024` costs ~49M params and inflates logits VRAM).
- **Base pretraining mix and context length:** Ratio of FineWeb-Edu vs. general/conversational web text; pretrain fast at `1024` or `2048`, extend to `4096` in mid-training via RoPE `theta` if needed.
- **Experiment tracking:** Local JSONL/plots vs. TensorBoard vs. W&B.
- **Synthetic data and judging helpers:** Option to use local `llama-swap` models on `homelab` or external APIs later for log anonymization, filtering, and preference pair generation.
