"""CLI entrypoint for Stage 3 two-phase pretraining (Base + Twitch Mid-Training).

Single-GPU local smoke test:
    python scripts/train.py --preset sanity --phase base --run-name local_smoke \
        --shards-dir data/shards --batch-size 4 --grad-accum 2 --max-steps 20 \
        --log-every 5 --eval-every 10 --eval-batches 2 --ckpt-every 10 --no-compile

Homelab 2x R9700 DDP (Phase 1 Base — open-ended WSD Stable plateau):
    ./scripts/homelab-run.sh torchrun --standalone --nproc_per_node=2 scripts/train.py \
        --preset sanity --phase base --run-name sanity_base_v1 --max-tokens 2000000000

Homelab 2x R9700 DDP (Phase 2 Mid-Training — branch cooldown from a Phase 1 checkpoint):
    ./scripts/homelab-run.sh torchrun --standalone --nproc_per_node=2 scripts/train.py \
        --preset sanity --phase mid --run-name sanity_mid_v1 \
        --branch-from runs/sanity_base_v1/checkpoints/final.pt --max-tokens 500000000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatter.model import ChatterLM, ModelConfig
from chatter.train.checkpoint import load_checkpoint, save_checkpoint
from chatter.train.data import MixedShardLoader, ShardStream, read_shard_header
from chatter.train.optim import VALID_DECAY_TYPES, WSDSchedule, build_optimizer
from chatter.train.sample import generate
from chatter.train.trainer import TrainConfig, run_training

PRESET_DEFAULTS: dict[str, dict[str, float | int]] = {
    "sanity": {
        "batch_size": 16,
        "grad_accum": 8,
        "peak_lr": 6e-4,
        "warmup_steps": 200,
        "eval_every": 200,
        "ckpt_every": 500,
    },
    "target": {
        "batch_size": 8,
        "grad_accum": 8,
        "peak_lr": 3e-4,
        "warmup_steps": 500,
        "eval_every": 500,
        "ckpt_every": 2500,
    },
}

PHASE_WEIGHTS: dict[str, dict[str, dict[str, float]]] = {
    "sanity": {
        "base": {"fineweb_edu": 0.50, "dclm": 0.40, "twitch": 0.10},
        "mid": {"fineweb_edu": 0.28, "dclm": 0.22, "twitch": 0.50},
    },
    # Lower Phase 1 Twitch weight (5%) keeps total Twitch exposure ~4 epochs
    # across 14B-16B Base + 2B Mid on the 411.5M-token Twitch corpus.
    "target": {
        "base": {"fineweb_edu": 0.53, "dclm": 0.42, "twitch": 0.05},
        "mid": {"fineweb_edu": 0.28, "dclm": 0.22, "twitch": 0.50},
    },
}

SAMPLE_PROMPTS: list[tuple[str, str]] = [
    ("The history of video games began in", "<|endoftext|>"),
    (
        (
            "<|meta|> pace: conversational <|chat|>\n"
            "<|msg|> u1: no way he just threw that entire run <|end|>\n"
            "<|msg|> u2:"
        ),
        "<|end|>",
    ),
    (
        (
            "<|meta|> pace: conversational <|chat|>\n"
            "<|msg|> u1: chat what should I eat for dinner tonight <|end|>\n"
            "<|msg|> u2:"
        ),
        "<|end|>",
    ),
    (
        (
            "<|meta|> pace: conversational <|chat|>\n"
            "<|msg|> broadcaster: alright chat one more boss attempt then I'm calling it <|end|>\n"
            "<|msg|> u1: you literally said that 45 minutes ago <|end|>\n"
            "<|msg|> u2: @u1 shh let him cook he actually got to phase 2 last try <|end|>\n"
            "<|msg|> u3:"
        ),
        "<|end|>",
    ),
    (
        (
            "<|meta|> pace: slow <|chat|>\n"
            "<|msg|> u1: anyone here ever built a custom keyboard? trying to pick switches <|end|>\n"
            "<|msg|> u2: @u1 yeah depends if you want linear or tactile, tactile feels way nicer for typing <|end|>\n"
            "<|pause|>\n"
            "<|msg|> u1: @u2 probably tactile then, mostly coding and gaming <|end|>\n"
            "<|msg|> u3:"
        ),
        "<|end|>",
    ),
]


def parse_weights(raw: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid weight entry {item!r}, expected domain=value")
        k, v = item.split("=", 1)
        weights[k.strip()] = float(v.strip())
    if not weights:
        raise ValueError("weights cannot be empty")
    return weights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pretrain or mid-train ChatterLM with DDP + WSD.")
    p.add_argument("--preset", choices=("sanity", "target"), default="sanity")
    p.add_argument("--phase", choices=("base", "mid"), default="base")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    p.add_argument("--tokenizer", type=Path, default=Path("artifacts/chatter_bpe_32k.json"))
    p.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Override domain weights, e.g. 'fineweb_edu=0.5,dclm=0.4,twitch=0.1'",
    )

    # Batch, seq, and horizon
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Additional tokens to train in this run (converted to steps)",
    )
    p.add_argument("--max-steps", type=int, default=None, help="Absolute target optimizer step")

    # Optimizer and WSD schedule
    p.add_argument("--peak-lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--decay-start-step", type=int, default=None)
    p.add_argument("--decay-steps", type=int, default=None)
    p.add_argument("--decay-type", choices=VALID_DECAY_TYPES, default="1-sqrt")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)

    # Eval, logging, checkpointing
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--ckpt-every", type=int, default=None)
    p.add_argument("--keep-last", type=int, default=3)
    p.add_argument("--sample-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--peak-tflops", type=float, default=129.3)

    # Runtime & resume/branching
    p.add_argument("--backend", choices=("flash", "efficient", "math", "auto"), default=None)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument(
        "--no-shuffle-shards",
        action="store_true",
        help="Keep lexicographic train_*.bin shard order instead of deterministic shuffling",
    )
    p.add_argument("--resume", type=Path, default=None, help="Exact resume (weights+opt+loader+rng)")
    p.add_argument(
        "--branch-from",
        type=Path,
        default=None,
        help="Branch Phase 2 cooldown from a Phase 1 checkpoint (weights+opt, fresh loader)",
    )
    return p.parse_args()


def discover_shards(
    shards_dir: Path,
    weights: dict[str, float],
    seq_len: int,
    vocab_size: int,
    rank: int,
    world_size: int,
    *,
    shuffle_shards: bool = True,
    seed: int = 42,
    phase: str = "base",
) -> tuple[dict[str, ShardStream], dict[str, ShardStream]]:
    train_streams: dict[str, ShardStream] = {}
    val_streams: dict[str, ShardStream] = {}

    for domain in sorted(weights.keys()):
        dom_dir = shards_dir / domain
        train_files = sorted(dom_dir.glob("train_*.bin"))
        if not train_files:
            raise FileNotFoundError(f"no train_*.bin shards found in {dom_dir}")
        if shuffle_shards and len(train_files) > 1:
            dom_seed = int.from_bytes(
                hashlib.sha256(f"{seed}:{phase}:{domain}".encode()).digest()[:8],
                "little",
            )
            perm = np.random.default_rng(dom_seed).permutation(len(train_files))
            train_files = [train_files[int(i)] for i in perm]
        train_streams[domain] = ShardStream(
            train_files,
            seq_len=seq_len,
            rank=rank,
            world_size=world_size,
            expected_vocab_size=vocab_size,
        )

        val_files = sorted(dom_dir.glob("val_*.bin"))
        if val_files:
            val_streams[domain] = ShardStream(
                val_files,
                seq_len=seq_len,
                rank=rank,
                world_size=world_size,
                expected_vocab_size=vocab_size,
            )

    return train_streams, val_streams


def build_sample_fn(
    tokenizer_path: Path,
    device: torch.device,
    max_new_tokens: int,
) -> Callable[[nn.Module], list[tuple[str, str]]] | None:
    if not tokenizer_path.exists() or max_new_tokens <= 0:
        return None
    tok = Tokenizer.from_file(str(tokenizer_path))

    def _sample(raw_model: nn.Module) -> list[tuple[str, str]]:
        results: list[tuple[str, str]] = []
        gen = torch.Generator(device=device).manual_seed(1234)
        for prompt, stop_str in SAMPLE_PROMPTS:
            ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=device)
            stop_id = tok.token_to_id(stop_str)
            out = generate(
                raw_model,
                ids,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                top_k=50,
                top_p=0.9,
                stop_token_id=stop_id,
                generator=gen,
            )
            new_ids = out[0, ids.shape[1] :].tolist()
            completion = tok.decode(new_ids, skip_special_tokens=False)
            results.append((prompt, completion))
            preview = completion.replace("\n", " ")[:120]
            print(f"  [sample] {prompt.splitlines()[-1]} -> {preview}")
        return results

    return _sample


def main() -> None:
    args = parse_args()
    if args.resume is not None and args.branch_from is not None:
        raise ValueError("pass at most one of --resume or --branch-from")
    if args.max_steps is None and args.max_tokens is None:
        raise ValueError("specify either --max-tokens or --max-steps")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if world_size > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend)

    try:
        defaults = PRESET_DEFAULTS[args.preset]
        batch_size = args.batch_size if args.batch_size is not None else int(defaults["batch_size"])
        grad_accum = args.grad_accum if args.grad_accum is not None else int(defaults["grad_accum"])
        peak_lr = args.peak_lr if args.peak_lr is not None else float(defaults["peak_lr"])
        warmup_steps = (
            args.warmup_steps if args.warmup_steps is not None else int(defaults["warmup_steps"])
        )
        eval_every = (
            args.eval_every if args.eval_every is not None else int(defaults["eval_every"])
        )
        ckpt_every = (
            args.ckpt_every if args.ckpt_every is not None else int(defaults["ckpt_every"])
        )
        weights = (
            parse_weights(args.weights)
            if args.weights
            else dict(PHASE_WEIGHTS[args.preset][args.phase])
        )

        model_cfg = ModelConfig.sanity() if args.preset == "sanity" else ModelConfig.target()
        seq_len = args.seq_len if args.seq_len is not None else model_cfg.max_seq_len
        if seq_len > model_cfg.max_seq_len:
            model_cfg = replace(model_cfg, max_seq_len=seq_len)
        if args.backend is not None:
            model_cfg = replace(model_cfg, sdpa_backend=args.backend)
        elif device.type == "cpu" and model_cfg.sdpa_backend in ("flash", "efficient"):
            model_cfg = replace(model_cfg, sdpa_backend="math")

        torch.manual_seed(args.seed)
        raw_model = ChatterLM(model_cfg).to(device)
        optimizer = build_optimizer(
            raw_model,
            lr=peak_lr,
            weight_decay=args.weight_decay,
            fused=(device.type == "cuda"),
        )

        shuffle_shards = not args.no_shuffle_shards
        train_streams, val_streams = discover_shards(
            args.shards_dir,
            weights,
            seq_len=seq_len,
            vocab_size=model_cfg.vocab_size,
            rank=rank,
            world_size=world_size,
            shuffle_shards=shuffle_shards,
            seed=args.seed,
            phase=args.phase,
        )
        train_loader = MixedShardLoader(
            train_streams, weights, batch_size=batch_size, seed=args.seed
        )

        shape_keys = (
            "d_model",
            "n_layers",
            "n_heads",
            "n_kv_heads",
            "d_ff",
            "vocab_size",
            "qk_norm",
            "tie_embeddings",
        )
        cur_cfg_dict = asdict(model_cfg)

        start_step = 0
        start_tokens = 0
        if args.resume is not None:
            meta = load_checkpoint(
                args.resume, raw_model, optimizer=optimizer, loader=train_loader, restore_rng=True
            )
            for k in shape_keys:
                if meta.model_cfg.get(k) != cur_cfg_dict[k]:
                    raise ValueError(
                        f"checkpoint model_cfg mismatch on {k!r}: "
                        f"{meta.model_cfg.get(k)} != {cur_cfg_dict[k]}"
                    )
            start_step, start_tokens = meta.step, meta.tokens_seen
        elif args.branch_from is not None:
            meta = load_checkpoint(
                args.branch_from, raw_model, optimizer=optimizer, loader=None, restore_rng=False
            )
            for k in shape_keys:
                if meta.model_cfg.get(k) != cur_cfg_dict[k]:
                    raise ValueError(
                        f"checkpoint model_cfg mismatch on {k!r}: "
                        f"{meta.model_cfg.get(k)} != {cur_cfg_dict[k]}"
                    )
            start_step, start_tokens = meta.step, meta.tokens_seen
            if args.warmup_steps is None:
                warmup_steps = 0

        tokens_per_step = batch_size * seq_len * world_size * grad_accum
        if args.max_steps is not None:
            max_steps = args.max_steps
        else:
            extra_steps = math.ceil(args.max_tokens / tokens_per_step)
            max_steps = start_step + extra_steps

        # Resolve WSD decay parameters cleanly for Phase 1 (open-ended) vs Phase 2 (cooldown)
        decay_start_step = args.decay_start_step
        decay_steps = args.decay_steps if args.decay_steps is not None else 0
        if args.phase == "mid":
            if decay_start_step is None:
                decay_start_step = start_step
            if decay_steps <= 0:
                decay_steps = max_steps - decay_start_step
        elif decay_start_step is not None and decay_steps <= 0:
            decay_steps = max_steps - decay_start_step

        schedule = WSDSchedule(
            peak_lr=peak_lr,
            min_lr=args.min_lr,
            warmup_steps=warmup_steps,
            decay_start_step=decay_start_step,
            decay_steps=decay_steps,
            decay_type=args.decay_type,
        )

        ddp_model: nn.Module | None = None
        train_model: nn.Module = raw_model
        if world_size > 1:
            ddp_model = DDP(
                raw_model, device_ids=[local_rank] if device.type == "cuda" else None
            )
            train_model = ddp_model
        if not args.no_compile and device.type == "cuda":
            train_model = torch.compile(train_model)

        out_dir = args.runs_dir / args.run_name
        train_cfg = TrainConfig(
            grad_accum=grad_accum,
            max_steps=max_steps,
            max_grad_norm=args.max_grad_norm,
            log_every=args.log_every,
            eval_every=eval_every,
            eval_batches=args.eval_batches,
            ckpt_every=ckpt_every,
            keep_last=args.keep_last,
            out_dir=out_dir,
            peak_tflops=args.peak_tflops,
            use_amp=not args.no_amp,
        )

        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            n_params = sum(p.numel() for p in raw_model.parameters())
            snapshot = {
                "preset": args.preset,
                "phase": args.phase,
                "run_name": args.run_name,
                "world_size": world_size,
                "n_params": n_params,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "tokens_per_step": tokens_per_step,
                "start_step": start_step,
                "start_tokens": start_tokens,
                "weights": weights,
                "model_cfg": asdict(model_cfg),
                "schedule": asdict(schedule),
                "train_cfg": {**asdict(train_cfg), "out_dir": str(train_cfg.out_dir)},
                "train_shards": {k: len(s.shard_paths) for k, s in train_streams.items()},
                "train_shard_preview": {
                    k: [p.name for p in s.shard_paths[:5]] for k, s in train_streams.items()
                },
                "val_shards": {k: len(s.shard_paths) for k, s in val_streams.items()},
                "shuffle_shards": shuffle_shards,
                "compile": not args.no_compile and device.type == "cuda",
                "resume": str(args.resume) if args.resume else None,
                "branch_from": str(args.branch_from) if args.branch_from else None,
            }
            (out_dir / "config.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            print(
                f"[Train] run={args.run_name} | preset={args.preset} ({n_params:,} params) | "
                f"phase={args.phase} | world={world_size} | GBS={tokens_per_step:,} tok/step | "
                f"steps={start_step}->{max_steps} | weights={weights}"
            )
            planned_tokens = max(0, max_steps - start_step) * tokens_per_step
            total_w = sum(weights.values())
            epoch_parts: list[str] = []
            for domain, stream in train_streams.items():
                unique_tok = sum(read_shard_header(p).num_tokens for p in stream.shard_paths)
                dom_tok = planned_tokens * (weights[domain] / total_w)
                epochs = dom_tok / unique_tok if unique_tok > 0 else 0.0
                epoch_parts.append(f"{domain}: {unique_tok / 1e9:.2f}B ({epochs:.2f} ep)")
            print(f"[Data] shuffle_shards={shuffle_shards} | " + " | ".join(epoch_parts))

        sample_fn = build_sample_fn(args.tokenizer, device, args.sample_tokens) if rank == 0 else None

        final_state = run_training(
            cfg=train_cfg,
            train_model=train_model,
            optimizer=optimizer,
            schedule=schedule,
            train_loader=train_loader,
            device=device,
            ddp_model=ddp_model,
            val_streams=val_streams or None,
            sample_fn=sample_fn,
            start_step=start_step,
            start_tokens=start_tokens,
            rank=rank,
            world_size=world_size,
        )

        # Save a non-rolling final milestone checkpoint cleanly for Phase 2 branching or Stage 4 SFT
        save_checkpoint(
            out_dir / "checkpoints",
            step=final_state.step,
            tokens_seen=final_state.tokens_seen,
            model=train_model,
            optimizer=optimizer,
            loader=train_loader,
            rank=rank,
            filename="final.pt",
        )
        if world_size > 1 and dist.is_initialized():
            dist.barrier()
        if rank == 0:
            print(
                f"[Done] step={final_state.step} | tokens_seen={final_state.tokens_seen:,} | "
                f"final checkpoint -> {out_dir / 'checkpoints' / 'final.pt'}"
            )
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
