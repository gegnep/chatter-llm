"""Stream HuggingFace web corpora (FineWeb-Edu, DCLM) into uint16 binary shards.

Usage:
    python scripts/etl/shard_web.py --source fineweb-edu --max-train-tokens 5000000000
    python scripts/etl/shard_web.py --source dclm --max-train-tokens 4000000000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatter.train.data import TOKEN_DTYPE, write_shard

SOURCE_PRESETS: dict[str, dict[str, str | None]] = {
    "fineweb-edu": {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-100BT",
        "out_dir": "data/shards/fineweb_edu",
    },
    "dclm": {
        "dataset": "mlfoundations/dclm-baseline-1.0-parquet",
        "config": "default",
        "out_dir": "data/shards/dclm",
    },
}

MOJIBAKE_MARKERS = ("\ufffd", "â??", "â€", "Ã©", "Ã¨", "Ã¶", "Ã¼")


def is_clean_english_doc(text: str, min_chars: int = 100, min_ascii_ratio: float = 0.85) -> bool:
    if len(text) < min_chars:
        return False
    for marker in MOJIBAKE_MARKERS:
        if marker in text:
            return False
    ascii_chars = sum(1 for ch in text if 0x20 <= ord(ch) <= 0x7E or ch in "\n\r\t")
    return (ascii_chars / len(text)) >= min_ascii_ratio


def write_manifest(
    out_dir: Path,
    source: str,
    dataset: str,
    config: str | None,
    tokenizer_path: Path,
    vocab_size: int,
    eot_id: int,
    val_shards: list[dict[str, object]],
    train_shards: list[dict[str, object]],
    docs_kept: int,
    docs_skipped: int,
) -> None:
    manifest = {
        "domain": source,
        "dataset": dataset,
        "config": config,
        "tokenizer": str(tokenizer_path),
        "vocab_size": vocab_size,
        "eot_id": eot_id,
        "val_tokens": sum(int(s["tokens"]) for s in val_shards),
        "train_tokens": sum(int(s["tokens"]) for s in train_shards),
        "docs_kept": docs_kept,
        "docs_skipped": docs_skipped,
        "val_shards": val_shards,
        "train_shards": train_shards,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream web datasets into uint16 binary shards")
    parser.add_argument("--source", choices=tuple(SOURCE_PRESETS.keys()), required=True)
    parser.add_argument("--dataset", type=str, default=None, help="Override HF dataset repo")
    parser.add_argument("--config", type=str, default=None, help="Override HF dataset config")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/chatter_bpe_32k.json"))
    parser.add_argument("--val-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--max-train-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--batch-docs", type=int, default=1024)
    args = parser.parse_args()

    preset = SOURCE_PRESETS[args.source]
    dataset_name = args.dataset or str(preset["dataset"])
    config_name = args.config if args.config is not None else preset["config"]
    out_dir = args.out_dir or Path(str(preset["out_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tok.get_vocab_size()
    eot_id = tok.token_to_id("<|endoftext|>")
    if eot_id is None:
        raise ValueError("tokenizer missing <|endoftext|> token")

    print(
        f"[{args.source}] streaming {dataset_name} ({config_name}) -> {out_dir}\n"
        f"  val_tokens={args.val_tokens:,} | shard_tokens={args.shard_tokens:,} | "
        f"max_train_tokens={args.max_train_tokens:,}"
    )

    ds = load_dataset(dataset_name, name=config_name, split="train", streaming=True)

    val_shards: list[dict[str, object]] = []
    train_shards: list[dict[str, object]] = []

    writing_val = args.val_tokens > 0
    target_size = args.val_tokens if writing_val else args.shard_tokens
    buf = np.empty(target_size, dtype=TOKEN_DTYPE)
    pos = 0
    train_written = 0
    train_shard_idx = 0
    docs_kept = 0
    docs_skipped = 0
    t0 = time.perf_counter()

    batch_texts: list[str] = []

    def flush_batch(texts: list[str]) -> bool:
        nonlocal writing_val, target_size, buf, pos, train_written, train_shard_idx
        encodings = tok.encode_batch(texts)
        for enc in encodings:
            arr = np.asarray(enc.ids + [eot_id], dtype=TOKEN_DTYPE)
            offset = 0
            while offset < arr.size:
                if not writing_val and train_written >= args.max_train_tokens:
                    return True
                take = min(target_size - pos, arr.size - offset)
                buf[pos : pos + take] = arr[offset : offset + take]
                pos += take
                offset += take

                if pos == target_size:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    if writing_val:
                        shard_path = out_dir / "val_0000.bin"
                        write_shard(shard_path, buf, vocab_size=vocab_size)
                        val_shards.append({"file": shard_path.name, "tokens": int(pos)})
                        print(f"  wrote {shard_path} ({pos:,} tok, {elapsed:.1f}s)")
                        writing_val = False
                        remaining = args.max_train_tokens - train_written
                        if remaining <= 0:
                            return True
                        target_size = min(args.shard_tokens, remaining)
                        buf = np.empty(target_size, dtype=TOKEN_DTYPE)
                        pos = 0
                    else:
                        shard_path = out_dir / f"train_{train_shard_idx:04d}.bin"
                        write_shard(shard_path, buf, vocab_size=vocab_size)
                        train_shards.append({"file": shard_path.name, "tokens": int(pos)})
                        train_written += pos
                        rate = (train_written + args.val_tokens) / elapsed / 1e6
                        print(
                            f"  wrote {shard_path} ({pos:,} tok | total train={train_written:,} | "
                            f"{rate:.2f}M tok/s)"
                        )
                        train_shard_idx += 1
                        remaining = args.max_train_tokens - train_written
                        write_manifest(
                            out_dir,
                            args.source,
                            dataset_name,
                            config_name,
                            args.tokenizer,
                            vocab_size,
                            eot_id,
                            val_shards,
                            train_shards,
                            docs_kept,
                            docs_skipped,
                        )
                        if remaining <= 0:
                            return True
                        target_size = min(args.shard_tokens, remaining)
                        if buf.size != target_size:
                            buf = np.empty(target_size, dtype=TOKEN_DTYPE)
                        pos = 0
        return False

    done = False
    for row in ds:
        text = (row.get("text") or "").strip()
        if not is_clean_english_doc(text):
            docs_skipped += 1
            continue
        docs_kept += 1
        batch_texts.append(text)
        if len(batch_texts) >= args.batch_docs:
            done = flush_batch(batch_texts)
            batch_texts.clear()
            if done:
                break

    if not done and batch_texts:
        flush_batch(batch_texts)

    # Flush any remaining tail shard if we hit end-of-stream before max_train_tokens
    if not writing_val and pos > 0 and train_written < args.max_train_tokens:
        shard_path = out_dir / f"train_{train_shard_idx:04d}.bin"
        write_shard(shard_path, buf[:pos], vocab_size=vocab_size)
        train_shards.append({"file": shard_path.name, "tokens": int(pos)})
        train_written += pos
        print(f"  wrote tail {shard_path} ({pos:,} tok)")

    write_manifest(
        out_dir,
        args.source,
        dataset_name,
        config_name,
        args.tokenizer,
        vocab_size,
        eot_id,
        val_shards,
        train_shards,
        docs_kept,
        docs_skipped,
    )
    print(
        f"\nDone [{args.source}]: train={train_written:,} tok ({len(train_shards)} shards), "
        f"val={sum(int(s['tokens']) for s in val_shards):,} tok, "
        f"kept={docs_kept:,} docs, skipped={docs_skipped:,}"
    )


if __name__ == "__main__":
    main()
