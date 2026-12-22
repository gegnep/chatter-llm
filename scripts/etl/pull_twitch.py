"""Pull recent daily chat JSON logs across multiple channels from JustLog instances.

Usage:
    python scripts/etl/pull_twitch.py --max-mb-per-channel 8 --max-days 14
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from channels import ALL_CHANNELS, JUSTLOG_HOSTS

USER_AGENT = "chatter-llm-etl/0.1"


def fetch_bytes(url: str, timeout: int = 25) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return None


def write_atomic(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, dest)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass


def list_days(channel: str) -> tuple[str | None, list[tuple[int, int, int]]]:
    for host in JUSTLOG_HOSTS:
        body = fetch_bytes(f"https://{host}/list?channel={channel}")
        if body is None:
            continue
        try:
            logs = json.loads(body).get("availableLogs", [])
            days = sorted(
                ((int(x["year"]), int(x["month"]), int(x["day"])) for x in logs),
                reverse=True,  # newest first
            )
            if days:
                return host, days
        except (ValueError, KeyError, TypeError):
            continue
    return None, []


def pull_channel(
    channel: str,
    out_dir: Path,
    max_days: int,
    max_bytes: int,
) -> dict:
    host, days = list_days(channel)
    if not host or not days:
        return {"channel": channel, "host": None, "fetched": 0, "cached": 0, "bytes": 0}

    ch_dir = out_dir / channel
    ch_dir.mkdir(parents=True, exist_ok=True)

    # Skip index 0 (today's partial UTC day) when enough history exists
    selected = days[1 : 1 + max_days] if len(days) > 2 else days[:max_days]

    fetched = 0
    cached = 0
    total_bytes = 0

    for y, m, d in selected:
        if total_bytes >= max_bytes:
            break
        target = ch_dir / f"{y:04d}-{m:02d}-{d:02d}.json"
        if target.exists():
            cached += 1
            total_bytes += target.stat().st_size
            continue

        body = None
        for try_host in [host] + [h for h in JUSTLOG_HOSTS if h != host]:
            body = fetch_bytes(f"https://{try_host}/channel/{channel}/{y}/{m}/{d}?json")
            if body is not None:
                break

        if body is None:
            continue

        write_atomic(target, body)
        fetched += 1
        total_bytes += len(body)

    return {
        "channel": channel,
        "host": host,
        "fetched": fetched,
        "cached": cached,
        "bytes": total_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull multi-channel Twitch chat logs from JustLog")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/twitch"))
    parser.add_argument("--max-days", type=int, default=14, help="Max recent days per channel")
    parser.add_argument(
        "--max-mb-per-channel",
        type=float,
        default=8.0,
        help="Cap raw JSON MB per channel so big streams do not drown out smaller chats",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--channels", nargs="*", default=None, help="Optional subset of channels")
    args = parser.parse_args()

    channels = args.channels or ALL_CHANNELS
    max_bytes = int(args.max_mb_per_channel * 1024 * 1024)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(pull_channel, ch, args.out_dir, args.max_days, max_bytes): ch
            for ch in channels
        }
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            mb = res["bytes"] / (1024 * 1024)
            print(
                f"  {res['channel']:18s} host={str(res['host']):16s} "
                f"fetched={res['fetched']:2d} cached={res['cached']:2d} size={mb:5.2f} MiB"
            )

    total_mb = sum(r["bytes"] for r in results) / (1024 * 1024)
    print(f"\nDone: {len(results)} channels, {total_mb:.1f} MiB raw JSON in {args.out_dir}")


if __name__ == "__main__":
    main()
