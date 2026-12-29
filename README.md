# Chatter LLM

A pet project custom LLM built in pure PyTorch (tokenizer, architecture, sharded dataloader, DDP training loop, and planned SFT/DPO) to generate context-aware live Twitch chat.
Built by hand, from scratch, to learn every layer of the modern LLM stack from first principles, with AI agents tutoring me through the process instead of writing implementations for me.
Runs natively on 2x AMD `gfx1201` via ROCm and reproducible with `flake.nix` devShells.

![Sanity 5B+1.5B Training Curves](docs/assets/sanity_v1_curves.png)

## Project Scope

- **Written from scratch (pure PyTorch / Python):**
    - [Tokenizer](chatter/tokenizer/train_full.py): Pure Python [ByteBPE](chatter/tokenizer/bpe.py) implementation along with [benchmarks](chatter/tokenizer/eval_tokenizer.py) to gauge compression and emote fertility within the tokenizer.
    - [Model](chatter/model/model.py): Llama/Qwen-style decoder, including FP32-accumulated [RMSNorm](chatter/model/norm.py), split-half [RoPE](chatter/model/rope.py), [GQA + QK-Norm](chatter/model/attention.py), [SwiGLU](chatter/model/mlp.py), weight tying, and residual init scaling.
    - [Training](scripts/train.py): `uint16` `np.memmap` binary shards + lockstep DDP [MixedShardLoader](chatter/train/data.py), [WSD + decoupled AdamW](chatter/train/optim.py), [atomic checkpointing](chatter/train/checkpoint.py) allowing save/resume/branch, top-k/top-p [`generate()`](chatter/train/sample.py), and `ddp.no_sync()` [training loop](chatter/train/trainer.py).
- **External libraries used:** PyTorch `2.15.0` (ROCm / HIP `7.2.53211`), HuggingFace `tokenizers` (Rust BPE for training the production `32,768` vocab after implementing `ByteBPE` by hand), `datasets` (web ETL streaming), and TensorBoard.

## Pipeline Overview

```mermaid
flowchart LR
    A["100-ch Twitch Logs + FineWeb-Edu + DCLM"] --> B["Clean + Balance + Tokenize (chatter-32k)"]
    B --> C["uint16 Binary Shards (18.4B tok)"]
    C --> D["Phase 1 Base (50/40/10, WSD Plateau)"]
    D --> E["Phase 2 Mid-Training (28/22/50, 1-sqrt Cooldown)"]
    E --> F["Stage 4 SFT + DPO/GRPO (Planned)"]
    F --> G["Stage 5 Eval + Bot Arena (Planned)"]
```

**Two-phase WSD:** Only training on Twitch logs ends up in a model that doesn't understand grammar and lacks world knowledge, since chat consists primarily of short fragments and reactions. Phase 1 teaches the model a general English foundation (50% FineWeb-Edu + 40% DCLM) while keeping 10% chat in the mix so chat syntax and emotes stay alive throughout the process. Keeping Phase 1 on an open-ended WSD with a constant LR plateau allows me to continuously scale token counts with no commitments, and allows a clean transition to Phase 2. Phase 2 contains a mix of 28/22/50 FineWeb-Edu/DCLM/Twitch chat plus `1-sqrt` LR decay to further reinforce chat behavior and prevent forgetting via web replay.

## Model Architecture

| Parameter | Sanity (`100.7M`) | Target (`466.7M`) |
| --- | ---: | ---: |
| Parameters (tied embeddings) | `100,684,032` | `466,682,112` |
| Layers (`n_layers`) | `12` | `24` |
| Model dim (`d_model`) | `768` | `1280` |
| Query / KV heads (`n_heads` / `n_kv_heads`) | `12` / `4` (`3:1` GQA) | `20` / `4` (`5:1` GQA) |
| Head dim (`d_head`) | `64` | `64` |
| SwiGLU FFN dim (`d_ff`) | `2048` | `3584` |
| Context length (`max_seq_len`) | `1024` | `2048` |
| Vocab size (`chatter-32k`) | `32,768` | `32,768` |

Architectural details: Pre-Norm `RMSNorm` (FP32 variance accumulation), split-half `RoPE`, `QK-Norm` before `RoPE`, bias-free `SwiGLU`, `Normal(0, 0.02)` init with `0.02 / sqrt(2L)` residual projection scaling on `w_o` and `w_down`, and FP32 cross-entropy loss.

## Measured Results

### Custom Tokenizer (`chatter-32k`)

Trained on a balanced Twitch + web sample with 64 reserved special tokens (`<|endoftext|>`, `<|meta|>`, `<|chat|>`, `<|msg|>`, `<|end|>`, `<|pause|>`, plus reserved `<|think|>` / `<|tool_call|>` slots).

| Tokenizer | Vocab Size | Twitch Raw (B/tok) [^1] | Web (B/tok) | Emote Fertility | 1-Token Emotes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chatter-32k` (custom) | `32,768` | **`3.75`** | `4.25` | **`1.24`** | **`19 / 25`** |
| `gpt2-50k` | `50,257` | `3.06` | `4.42` | `2.52` | `1 / 25` |
| `qwen3-151k` | `151,669` | `2.89` | `4.40` | `2.76` | `2 / 25` |

[^1]: Raw Twitch strips `<|...|>` tags so `gpt2-50k` and `qwen3-151k` aren't penalized for custom special tokens.

A compact tokenizer is the backbone of the model. With a 32k token vocabulary, my model at the target configuration has a `41.9M` parameter tied embedding/LM head, vs `194M` params if I had used `qwen3`'s tokenizer. This also keeps my cross-entropy logits tensor `4.6x` smaller at the target configuration (`2.0 GiB` vs `9.3 GiB`). At the cost of *slightly* more tokens on traditional web text (within ~3.5% of `qwen3`), I cut emote fertility by more than half (`1.24` vs `2.52`-`2.76`, with `19/25` tested emotes costing 1 token) and pack 22-30% more raw Twitch bytes per context window.

### Dual-R9700 (`gfx1201`) Training Throughput

Measured on `homelab` (2x AMD Radeon AI PRO R9700, `64 GiB` total VRAM, `129.3 TFLOPS` single-GPU `bf16` GEMM baseline, `8.77 GB/s` PCIe RCCL busbw).

| Preset | Setup | Microbatch (`B`) | Grad Accum | Global Batch | Throughput | MFU | Peak VRAM / GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sanity (`100.7M`, `T=1024`) | 2x DDP eager | `16` | `1` | `32,768` | `71.6k tok/s` | `18.3%` | `18.02 GiB` |
| Sanity (`100.7M`, `T=1024`) | 2x DDP + `compile` | `16` | `1` | `32,768` | `111.5k tok/s` | `28.5%` | `10.09 GiB` |
| Sanity (`100.7M`, `T=1024`) | 2x DDP + `compile` + `no_sync()` (live) | `16` | `8` | `262,144` | **`136.1k tok/s`** | **`34.8%`** | `10.46 GiB` |
| Target (`466.7M`, `T=2048`) | 2x DDP + `compile` (profiled) | `8` | `1` | `32,768` | **`32.4k tok/s`** | **`39.8%`** | `28.11 GiB` |

### Sanity Pretraining (`sanity_base_v1` -> `sanity_mid_v1`, 6.5B Tokens)

- **Corpus (`18.4B` uint16 tokens):** `10.0B` FineWeb-Edu, `8.0B` DCLM, `411.5M` Twitch chat (`100` English channels, `max_hype_ratio=0.20`).
- **Mix / schedule (`GBS = 262,144`):**
    - **Phase 1 (Base):** `50%` FineWeb-Edu / `40%` DCLM / `10%` Twitch, `19,074` steps (`5.0B` tok, `~10.4 hr`), open-ended WSD plateau at `lr = 6e-4`.
    - **Phase 2 (Mid-Training):** `28%` FineWeb-Edu / `22%` DCLM / `50%` Twitch, `5,723` steps (`1.5B` tok, `~3.1 hr`), `1-sqrt` decay `6e-4 -> 0`.

| Domain | Step 200 (`52M` tok) | Step 19,074 (`5.0B` tok) | Step 24,797 (`6.5B` tok) |
| --- | ---: | ---: | ---: |
| `fineweb_edu` | `5.5276` (ppl `251.5`) | `3.1654` (ppl `23.7`) | **`3.0509`** (ppl `21.1`) |
| `dclm` | `5.3980` (ppl `221.0`) | `3.3321` (ppl `28.0`) | **`3.1788`** (ppl `24.0`) |
| `twitch` | `3.7890` (ppl `44.2`) | `2.4040` (ppl `11.1`) | **`2.2180`** (ppl `9.2`) |

### Sample Progression (`sanity_base_v1` -> `sanity_mid_v1`)

```text
Prompt: <|meta|> pace: conversational <|chat|>
        <|msg|> u1: chat what should I eat for dinner tonight <|end|>
        <|msg|> u2:

Step    200 (0.05B tok): @u7 you like to know what you want to go into the <|end|>
Step 19,000 (4.98B tok): @u1 I'm eating a lot of food, it's the best <|end|>
Step 24,797 (6.50B tok): @u1 potato salad <|end|>
```

```text
Prompt: The history of video games began in

Step    200 (0.05B tok): the direction of the world. So the first thing, we can do the story...
Step 19,000 (4.98B tok): 1956 when the Nintendo GameCube was released by Apple Inc. in 1965...
Step 24,797 (6.50B tok): the 1980s. But the popularity of the video game has grown significantly over the years. In 2017, the first ever Xbox 360 game was released...
```

## Engineering Notes

- **ROCm `gfx1201` GQA kernel reversal:** Early Stage 0 MHA microbenchmarks favored `EFFICIENT_ATTENTION` by 4x (`1.31 ms` vs `5.32 ms`), so I initially expected to default to it. Profiling the actual Target GQA shape (`20Q:4KV`, `T=2048`) flipped the result: `EFFICIENT_ATTENTION` rejected native `enable_gqa=True` and forced KV copies (`15.54 ms`), while `FLASH_ATTENTION` + native GQA at `d_head=64` hit `11.13 ms` and also beat `d_head=128` (`11.71 ms`). That benchmark locked `"flash"` + native GQA as the default in [attention.py](chatter/model/attention.py).
- **`torch.compile` + PCIe DDP communication:** Eager DDP was bottlenecked on both activation memory and my `8.77 GB/s` PCIe RCCL link (Target OOMed at `B=8`, and Sanity topped out at `71.6k tok/s`). Turning on `torch.compile` fused elementwise ops (`RMSNorm`, `RoPE`, `SwiGLU`) and cut activation VRAM by `33-48%`, letting Target run at `B=8` (`39.8%` MFU) with zero activation checkpointing. Pairing it with `ddp.no_sync()` across `grad_accum=8` amortized the PCIe AllReduce and lifted live Sanity training another `+22%` (`111.5k` -> `136.1k tok/s`, `34.8%` MFU).
- **Twitch corpus audit and window-local speaker IDs:** Auditing raw JustLog scrapes uncovered `64%` hype-spam windows, invisible `U+034F` duplicate-bypass characters, template channel bots, and dangling `@mentions` to users outside the window. I added Unicode normalization, bot filtering, and a `max_hype_ratio=0.20` pace cap in [build_chat_corpus.py](scripts/etl/build_chat_corpus.py). Remapping usernames to window-local IDs (`u1`, `u2`, `mod1`, `broadcaster`) also stops the model from wasting capacity memorizing random Twitch handles and keeps `@uN` replies grounded in context.
- **Unshuffled web stream val-loss staircase:** Watching `sanity_base_v1` live, `val/fineweb_edu_loss` kept dropping `-0.03` every `~2,000` steps and flattening in between while `val/twitch_loss` fell smoothly. Measuring `<|endoftext|>` density across shards traced it to a `~250M`-token document-length cycle in unshuffled `FineWeb-Edu` lining up with my sequential `val_0000.bin` slice. LR decay smoothed the curve during cooldown, and shard-order shuffling is queued before launching the Target `466.7M` run.

## Repository Layout

```text
chatter/
├── tokenizer/   # hand-written ByteBPE (bpe.py), 32k trainer, fertility/compression eval
├── model/       # ModelConfig, RMSNorm, RoPE, GQA+QK-Norm attention, SwiGLU, ChatterLM
└── train/       # uint16 memmap ShardStream/MixedShardLoader, WSD+AdamW, checkpoints, sampler, DDP trainer
scripts/
├── etl/         # 100-channel JustLog scraper, corpus cleaner/balancer, Twitch + web sharding
├── train.py     # two-phase DDP + WSD CLI entrypoint
├── profile_model.py
├── rocm_smoke_test.py
└── homelab-run.sh   # rsync + VRAM check + detached tmux launcher for homelab
tests/           # 80 unit + GPU parity tests across tokenizer, model, and training stack
flake.nix        # reproducible NixOS ROCm / CPU devShells (PyTorch + TensorBoard)
```

## Quickstart

```bash
# Enter reproducible devShell (ROCm default, or .#cpu)
nix develop

# Run test suite (80/80 passing, includes GPU backend & fused AdamW parity when ROCm is available)
pytest -q

# Profile throughput and VRAM on your GPU
python scripts/profile_model.py --preset sanity --compile

# Local single-GPU smoke test
python scripts/train.py --preset sanity --phase base --run-name local_smoke \
  --shards-dir data/shards --batch-size 4 --grad-accum 2 --max-steps 20 \
  --log-every 5 --eval-every 10 --eval-batches 2 --ckpt-every 10 --no-compile
```

## Roadmap

- [x] **Stage 0:** Pure Nix ROCm/PyTorch environment and dual-R9700 hardware baselines
- [x] **Stage 1:** Hand-written `ByteBPE` + custom `32,768` chat/web tokenizer
- [x] **Stage 2:** Pure-PyTorch `ChatterLM` decoder, parity tests, and `bf16` profiling
- [ ] **Stage 3:** Base pretraining + Twitch mid-training (`sanity_base_v1` 5.0B + `sanity_mid_v1` 1.5B complete -> Target `466.7M` next)
- [ ] **Stage 4:** Multi-turn chat SFT + DPO/GRPO post-training
- [ ] **Stage 5:** Quantitative eval suite, KV-cached inference, and side-by-side bot arena

See [PROGRESS.md](PROGRESS.md) for full measured baselines and [ROADMAP.md](ROADMAP.md) for design notes.
