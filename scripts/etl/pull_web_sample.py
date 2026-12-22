"""Stream a clean English web text sample from FineWeb for tokenizer training/eval.

Usage:
    python scripts/etl/pull_web_sample.py --train-mb 80 --eval-mb 2
"""

from __future__ import annotations

import argparse
from pathlib import Path
from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream English web text sample from FineWeb")
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    parser.add_argument("--config", default="sample-10BT")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tokenizer"))
    parser.add_argument("--train-mb", type=float, default=80.0)
    parser.add_argument("--eval-mb", type=float, default=2.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "web_train.txt"
    eval_path = args.out_dir / "web_eval.txt"

    train_target = int(args.train_mb * 1_000_000)
    eval_target = int(args.eval_mb * 1_000_000)

    print(f"Streaming {args.dataset} ({args.config}) -> {args.train_mb:.0f} MB train + {args.eval_mb:.0f} MB eval...")
    ds = load_dataset(args.dataset, name=args.config, split="train", streaming=True)

    train_bytes = 0
    eval_bytes = 0
    train_docs = 0
    eval_docs = 0

    with (
        train_path.open("w", encoding="utf-8") as f_train,
        eval_path.open("w", encoding="utf-8") as f_eval,
    ):
        for row in ds:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            chunk = text + "\n\n"
            chunk_bytes = len(chunk.encode("utf-8"))

            if eval_bytes < eval_target:
                f_eval.write(chunk)
                eval_bytes += chunk_bytes
                eval_docs += 1
            elif train_bytes < train_target:
                f_train.write(chunk)
                train_bytes += chunk_bytes
                train_docs += 1
            else:
                break

    print(f"Done: web_train={train_bytes / 1e6:.2f} MB ({train_docs} docs), web_eval={eval_bytes / 1e6:.2f} MB ({eval_docs} docs)")


if __name__ == "__main__":
    main()
