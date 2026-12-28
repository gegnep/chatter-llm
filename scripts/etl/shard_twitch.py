"""Tokenize cleaned JustLog Twitch windows into uint16 binary shards for Stage 3 pretraining.

Usage:
    python scripts/etl/shard_twitch.py \
        --raw-dir data/raw/twitch \
        --out-dir data/shards/twitch \
        --max-hype-ratio 0.20
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ETL_DIR = Path(__file__).resolve().parent
REPO_ROOT = ETL_DIR.parents[1]
for p in (str(REPO_ROOT), str(ETL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_chat_corpus import (
    balance_windows,
    load_channel_rows,
    serialize_window,
    split_into_windows,
)

from chatter.train.data import TOKEN_DTYPE, write_shard


def _process_channel(
    ch_dir: Path,
    eval_days: int,
    max_train_msgs: int,
) -> tuple[str, list[tuple[str, str]], list[tuple[str, str]], dict[str, int], dict[str, int], float]:
    t0 = time.perf_counter()
    day_files = sorted(ch_dir.glob("*.json"))
    ch = ch_dir.name
    if not day_files:
        return ch, [], [], {}, {}, 0.0

    if eval_days > 0 and len(day_files) > eval_days:
        train_files = day_files[:-eval_days]
        eval_files = day_files[-eval_days:]
    else:
        train_files = day_files
        eval_files = []

    tr_rows, tr_stats = load_channel_rows(train_files, ch)
    ev_rows, ev_stats = load_channel_rows(eval_files, ch)

    if max_train_msgs > 0 and len(tr_rows) > max_train_msgs:
        tr_rows = tr_rows[-max_train_msgs:]

    stats: Counter = Counter()
    stats.update(tr_stats)
    stats.update(ev_stats)

    tr_windows = split_into_windows(tr_rows)
    ev_windows = split_into_windows(ev_rows)

    train_rendered: list[tuple[str, str]] = []
    for w in tr_windows:
        rendered, pace = serialize_window(w)
        if "<|msg|>" in rendered:
            train_rendered.append((rendered, pace))

    eval_rendered: list[tuple[str, str]] = []
    for w in ev_windows:
        rendered, pace = serialize_window(w)
        if "<|msg|>" in rendered:
            eval_rendered.append((rendered, pace))

    info = {
        "train_days": len(train_files),
        "eval_days": len(eval_files),
        "train_windows": len(train_rendered),
        "eval_windows": len(eval_rendered),
    }
    return ch, train_rendered, eval_rendered, dict(stats), info, time.perf_counter() - t0


def tokenize_and_write_shards(
    windows: list[str],
    tok: Tokenizer,
    eot_id: int,
    vocab_size: int,
    out_dir: Path,
    prefix: str,
    shard_tokens: int,
    min_tail_tokens: int,
    batch_size: int = 1024,
) -> list[dict[str, object]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Twitch] Tokenizing {len(windows):,} {prefix} windows...", flush=True)
    t0 = time.perf_counter()
    buf = np.empty(shard_tokens, dtype=TOKEN_DTYPE)
    pos = 0
    shard_idx = 0
    written: list[dict[str, object]] = []

    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size]
        encodings = tok.encode_batch(batch)
        for enc in encodings:
            ids = enc.ids + [eot_id]
            arr = np.asarray(ids, dtype=TOKEN_DTYPE)
            offset = 0
            while offset < arr.size:
                take = min(shard_tokens - pos, arr.size - offset)
                buf[pos : pos + take] = arr[offset : offset + take]
                pos += take
                offset += take
                if pos == shard_tokens:
                    shard_path = out_dir / f"{prefix}_{shard_idx:04d}.bin"
                    write_shard(shard_path, buf, vocab_size=vocab_size)
                    written.append({"file": shard_path.name, "tokens": int(pos)})
                    print(
                        f"  wrote {shard_path} ({pos:,} tokens, {time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
                    shard_idx += 1
                    pos = 0

    if pos >= min_tail_tokens or (shard_idx == 0 and pos > 0):
        shard_path = out_dir / f"{prefix}_{shard_idx:04d}.bin"
        write_shard(shard_path, buf[:pos], vocab_size=vocab_size)
        written.append({"file": shard_path.name, "tokens": int(pos)})
        print(
            f"  wrote {shard_path} ({pos:,} tokens, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    return written


def main() -> None:
    default_workers = min(os.cpu_count() or 1, 8)
    parser = argparse.ArgumentParser(description="Build uint16 binary shards from JustLog JSONs")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/twitch"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/shards/twitch"))
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/chatter_bpe_32k.json"))
    parser.add_argument("--eval-days", type=int, default=2)
    parser.add_argument("--max-hype-ratio", type=float, default=0.20)
    parser.add_argument("--max-train-msgs-per-channel", type=int, default=0)
    parser.add_argument("--shard-tokens", type=int, default=50_000_000)
    parser.add_argument("--min-tail-tokens", type=int, default=65_536)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tok.get_vocab_size()
    eot_id = tok.token_to_id("<|endoftext|>")
    if eot_id is None:
        raise ValueError("tokenizer missing <|endoftext|> token")

    channel_dirs = [
        p for p in sorted(args.raw_dir.iterdir()) if p.is_dir() and any(p.glob("*.json"))
    ]
    workers = max(1, min(args.workers, len(channel_dirs) or 1))
    print(
        f"[Twitch] Parsing {len(channel_dirs)} channels from {args.raw_dir} "
        f"(workers={workers})...",
        flush=True,
    )

    # Schedule largest channels first to avoid tail stragglers; reassemble in sorted name order
    scheduled = sorted(
        channel_dirs,
        key=lambda d: sum(f.stat().st_size for f in d.glob("*.json")),
        reverse=True,
    )

    t_parse = time.perf_counter()
    results: dict[
        str, tuple[list[tuple[str, str]], list[tuple[str, str]], dict[str, int], dict[str, int]]
    ] = {}
    total = len(scheduled)

    def _record(
        done_idx: int,
        res: tuple[
            str, list[tuple[str, str]], list[tuple[str, str]], dict[str, int], dict[str, int], float
        ],
    ) -> None:
        ch, tr_ren, ev_ren, st, info, dt = res
        results[ch] = (tr_ren, ev_ren, st, info)
        print(
            f"  [{done_idx:3d}/{total}] {ch:<20} "
            f"train_win={info['train_windows']:6,}  eval_win={info['eval_windows']:5,}  "
            f"({dt:.1f}s)",
            flush=True,
        )

    if workers == 1:
        for idx, ch_dir in enumerate(scheduled, start=1):
            _record(
                idx,
                _process_channel(ch_dir, args.eval_days, args.max_train_msgs_per_channel),
            )
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [
                pool.submit(
                    _process_channel, ch_dir, args.eval_days, args.max_train_msgs_per_channel
                )
                for ch_dir in scheduled
            ]
            for idx, fut in enumerate(as_completed(futures), start=1):
                _record(idx, fut.result())

    total_stats: Counter = Counter()
    train_rendered: list[tuple[str, str]] = []
    eval_rendered: list[tuple[str, str]] = []
    per_channel: dict[str, dict[str, int]] = {}
    for ch in sorted(results):
        tr_ren, ev_ren, st, info = results[ch]
        total_stats.update(st)
        train_rendered.extend(tr_ren)
        eval_rendered.extend(ev_ren)
        per_channel[ch] = info

    balanced_train = balance_windows(train_rendered, args.max_hype_ratio, seed=args.seed)
    rng = random.Random(args.seed + 1)
    rng.shuffle(balanced_train)
    rng.shuffle(eval_rendered)

    train_paces = Counter(p for _, p in balanced_train)
    eval_paces = Counter(p for _, p in eval_rendered)

    print(
        f"[Twitch] {len(per_channel)} channels parsed in {time.perf_counter() - t_parse:.1f}s | "
        f"train_windows={len(balanced_train):,} (paces={dict(train_paces)}) | "
        f"eval_windows={len(eval_rendered):,}",
        flush=True,
    )

    val_shards = tokenize_and_write_shards(
        [txt for txt, _ in eval_rendered],
        tok,
        eot_id,
        vocab_size,
        args.out_dir,
        prefix="val",
        shard_tokens=args.shard_tokens,
        min_tail_tokens=1,
    )
    train_shards = tokenize_and_write_shards(
        [txt for txt, _ in balanced_train],
        tok,
        eot_id,
        vocab_size,
        args.out_dir,
        prefix="train",
        shard_tokens=args.shard_tokens,
        min_tail_tokens=args.min_tail_tokens,
    )

    manifest = {
        "domain": "twitch",
        "tokenizer": str(args.tokenizer),
        "vocab_size": vocab_size,
        "eot_id": eot_id,
        "max_hype_ratio": args.max_hype_ratio,
        "channels": len(per_channel),
        "train_tokens": sum(s["tokens"] for s in train_shards),
        "val_tokens": sum(s["tokens"] for s in val_shards),
        "train_pace_windows": dict(train_paces),
        "eval_pace_windows": dict(eval_paces),
        "clean_stats": dict(total_stats),
        "train_shards": train_shards,
        "val_shards": val_shards,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nDone: train={manifest['train_tokens']:,} tok ({len(train_shards)} shards), "
        f"val={manifest['val_tokens']:,} tok ({len(val_shards)} shards) -> {manifest_path}"
    )


if __name__ == "__main__":
    main()
