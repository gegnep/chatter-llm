"""Clean raw JustLog JSONs and serialize into chat windows for tokenizer/LM training.

Format per window:
    <|meta|> pace: conversational <|chat|>
    <|msg|> u1: message text <|end|>
    <|pause|>
    <|msg|> u2: @u1 reply text <|end|>

Usage:
    python scripts/etl/build_chat_corpus.py --raw-dir data/raw/twitch --out-dir data/tokenizer
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from channels import KNOWN_BOTS

# Strip invisible duplicate-bypass chars (U+034F CGJ, Chatterino U+E0000 tags, Braille blank, ZWJ/ZWS)
INVISIBLE_RE = re.compile(r"[\u034f\u061c\u180e\u200b-\u200f\u2060\u2800\ufeff\U000e0000-\U000e007f]+")
WHITESPACE_RE = re.compile(r"\s+")
INLINE_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
TRAILING_ESCAPE_RE = re.compile(r"(?:\s*\\+)+$")
MENTION_RE = re.compile(r"@([A-Za-z0-9_]{2,25})")

# Detect automated channel/minigame bot outputs even when the bot username is custom
BOT_TEXT_RE = re.compile(
    r"(?i)(?:"
    r"\btitle is currently:"
    r"|\btitle change\s*-"
    r"|\bthe title was previously changed\b"
    r"|\bhas not been changed since last stream:"
    r"|\bthe time is currently \d{1,2}:\d{2}\s*[ap]m\b"
    r"|\bwas last seen \d+[dhms]"
    r"|\bcurrently have [\d,]+\s+gold\b"
    r"|\blook what you reeled in!"
    r"|\bcatch a fish without bait\?"
    r"|\bhas been live for \d+"
    r"|\bno,\s+[a-z0-9_]+\s+is not live\b"
    r"|\bjust subscribed with prime\b"
    r"|\bgifted a tier \d sub\b"
    r")"
)

PAUSE_GAP_SECONDS = 60
SESSION_GAP_SECONDS = 45 * 60
MAX_WINDOW_MSGS = 120
MIN_WINDOW_MSGS = 4
EMOTE_RUN_KEEP = 2
COPYPASTA_MIN_LEN = 100
COPYPASTA_MAX_OCCURRENCES = 5
COPYPASTA_KEEP = 3
BOT_SUFFIX_MIN_COUNT = 50
BOT_TEMPLATE_BAN_HITS = 3


def parse_ts(raw: str) -> datetime:
    return datetime.fromisoformat(raw).astimezone(UTC)


def clean_text(raw: str) -> str:
    text = INVISIBLE_RE.sub("", raw)
    text = INLINE_URL_RE.sub("", text)
    text = TRAILING_ESCAPE_RE.sub("", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def extract_role(channel: str, user: str, badges: str) -> str:
    if user == channel or "broadcaster/" in badges:
        return "broadcaster"
    if "moderator/" in badges:
        return "mod"
    return "user"


def load_channel_rows(day_files: list[Path], channel: str) -> tuple[list[dict], Counter]:
    stats: Counter = Counter()
    seen_ids: set[str] = set()
    bot_template_hits: Counter = Counter()
    rows: list[dict] = []

    for path in sorted(day_files):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stats["corrupt_files"] += 1
            continue

        for m in payload.get("messages", []):
            if m.get("type", 1) != 1:
                stats["non_privmsg"] += 1
                continue

            tags = m.get("tags") or {}
            msg_id = m.get("id") or tags.get("id")
            if msg_id:
                if msg_id in seen_ids:
                    stats["deduped"] += 1
                    continue
                seen_ids.add(msg_id)

            user = (m.get("username") or m.get("displayName") or "").strip().lower()
            if not user:
                stats["empty"] += 1
                continue

            badges = tags.get("badges") or ""
            if user in KNOWN_BOTS or "bot-badge/" in badges:
                stats["bots"] += 1
                continue

            raw_text = m.get("text") or ""
            text = clean_text(raw_text)
            if not text:
                stats["empty"] += 1
                continue
            if text.startswith("!"):
                stats["commands"] += 1
                continue
            if BOT_TEXT_RE.search(text):
                bot_template_hits[user] += 1
                stats["bot_templates"] += 1
                continue

            reply_to = (
                tags.get("reply-parent-user-login")
                or tags.get("reply-parent-display-name")
                or ""
            ).strip().lower()

            rows.append(
                {
                    "ts": parse_ts(m["timestamp"]),
                    "user": user,
                    "role": extract_role(channel, user, badges),
                    "text": text,
                    "reply_to": reply_to,
                }
            )

    # Secondary bot heuristics: *bot usernames with high volume OR repeat bot-template senders
    counts = Counter(r["user"] for r in rows)
    extra_bots = {u for u, c in counts.items() if u.endswith("bot") and c > BOT_SUFFIX_MIN_COUNT}
    extra_bots |= {u for u, hits in bot_template_hits.items() if hits >= BOT_TEMPLATE_BAN_HITS}
    if extra_bots:
        before = len(rows)
        rows = [r for r in rows if r["user"] not in extra_bots]
        stats["bots"] += before - len(rows)

    rows.sort(key=lambda r: r["ts"])

    # Collapse consecutive identical emote spam runs (> EMOTE_RUN_KEEP)
    dedup_runs: list[dict] = []
    prev_text = None
    run_len = 0
    for r in rows:
        if r["text"] == prev_text:
            run_len += 1
        else:
            prev_text = r["text"]
            run_len = 1
        if run_len <= EMOTE_RUN_KEEP:
            dedup_runs.append(r)
        else:
            stats["emote_runs"] += 1
    rows = dedup_runs

    # Cap repeated long copypasta walls
    text_counts = Counter(r["text"] for r in rows)
    eligible_pasta = {
        t for t, c in text_counts.items()
        if len(t) >= COPYPASTA_MIN_LEN and c > COPYPASTA_MAX_OCCURRENCES
    }
    if eligible_pasta:
        seen_pasta: Counter = Counter()
        kept: list[dict] = []
        for r in rows:
            t = r["text"]
            if t in eligible_pasta:
                seen_pasta[t] += 1
                if seen_pasta[t] > COPYPASTA_KEEP:
                    stats["copypasta"] += 1
                    continue
            kept.append(r)
        rows = kept

    stats["kept_msgs"] += len(rows)
    return rows, stats


def classify_pace(window: list[dict]) -> str:
    if len(window) < 2:
        return "slow"
    span_min = max((window[-1]["ts"] - window[0]["ts"]).total_seconds() / 60.0, 0.25)
    mpm = len(window) / span_min
    if mpm < 2.0:
        return "slow"
    if mpm < 15.0:
        return "conversational"
    if mpm < 60.0:
        return "fast"
    return "hype"


def serialize_window(window: list[dict]) -> tuple[str, str]:
    pace = classify_pace(window)
    user_map: dict[str, str] = {}
    u_counter = 0
    mod_counter = 0

    def get_alias(username: str, role: str = "user") -> str:
        nonlocal u_counter, mod_counter
        if username in user_map:
            return user_map[username]
        if role == "broadcaster":
            alias = "broadcaster"
        elif role == "mod":
            mod_counter += 1
            alias = f"mod{mod_counter}"
        else:
            u_counter += 1
            alias = f"u{u_counter}"
        user_map[username] = alias
        return alias

    # Pre-register speakers in chronological order so mentions resolve consistently
    for r in window:
        get_alias(r["user"], r["role"])

    lines = [f"<|meta|> pace: {pace} <|chat|>"]
    prev_ts: datetime | None = None

    for r in window:
        if prev_ts is not None:
            gap = (r["ts"] - prev_ts).total_seconds()
            if gap >= PAUSE_GAP_SECONDS:
                lines.append("<|pause|>")
        prev_ts = r["ts"]

        speaker = get_alias(r["user"], r["role"])
        text = r["text"]

        # Rewrite @mentions ONLY for speakers present in this window (drop dangling mentions)
        def repl_mention(match: re.Match) -> str:
            mentioned = match.group(1).lower()
            if mentioned in user_map:
                return f"@{user_map[mentioned]}"
            return ""

        text = WHITESPACE_RE.sub(" ", MENTION_RE.sub(repl_mention, text)).strip()
        if not text:
            continue

        # If native Twitch reply lacks an @mention prefix and target spoke in this window, inject it
        reply_to = r["reply_to"]
        if reply_to and reply_to != r["user"] and reply_to in user_map and not text.startswith("@"):
            text = f"@{user_map[reply_to]} {text}"

        lines.append(f"<|msg|> {speaker}: {text} <|end|>")

    return "\n".join(lines), pace


def balance_windows(
    rendered_windows: list[tuple[str, str]],
    max_hype_ratio: float = 0.20,
    seed: int = 0,
) -> list[tuple[str, str]]:
    """Cap hype (>60 msg/min) windows to max_hype_ratio while preserving all other paces."""
    if max_hype_ratio <= 0.0 or max_hype_ratio >= 1.0:
        return rendered_windows

    non_hype = [item for item in rendered_windows if item[1] != "hype"]
    hype = [item for item in rendered_windows if item[1] == "hype"]
    if not non_hype or not hype:
        return rendered_windows

    max_hype = int(len(non_hype) * max_hype_ratio / (1.0 - max_hype_ratio))
    if len(hype) <= max_hype:
        return rendered_windows

    rng = random.Random(seed)
    rng.shuffle(hype)
    kept_hype = hype[:max_hype]
    combined = non_hype + kept_hype
    rng.shuffle(combined)
    return combined


def split_into_windows(rows: list[dict]) -> list[list[dict]]:
    windows: list[list[dict]] = []
    current: list[dict] = []
    prev_ts: datetime | None = None

    for r in rows:
        if prev_ts is not None and (r["ts"] - prev_ts).total_seconds() >= SESSION_GAP_SECONDS:
            if len(current) >= MIN_WINDOW_MSGS:
                windows.append(current)
            current = []

        current.append(r)
        prev_ts = r["ts"]

        if len(current) >= MAX_WINDOW_MSGS:
            windows.append(current)
            current = []

    if len(current) >= MIN_WINDOW_MSGS:
        windows.append(current)
    return windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and serialize Twitch chat windows")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/twitch"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/tokenizer"))
    parser.add_argument(
        "--eval-days",
        type=int,
        default=1,
        help="Hold out the newest N day files per channel into twitch_eval.txt",
    )
    parser.add_argument(
        "--max-train-msgs-per-channel",
        type=int,
        default=40000,
        help="Cap cleaned train messages per channel so huge streams do not dominate tokenizer merges (0 = no cap)",
    )
    parser.add_argument(
        "--max-hype-ratio",
        type=float,
        default=0.20,
        help="Cap hype (>60 msg/min) train windows to this fraction (0 = no cap)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "twitch_train.txt"
    eval_path = args.out_dir / "twitch_eval.txt"
    stats_path = args.out_dir / "twitch_stats.json"

    total_stats: Counter = Counter()
    pace_counts: Counter = Counter()
    per_channel: dict[str, dict] = {}
    all_train_windows: list[tuple[str, str]] = []
    all_eval_windows: list[tuple[str, str]] = []

    for ch_dir in sorted(p for p in args.raw_dir.iterdir() if p.is_dir()):
        day_files = sorted(ch_dir.glob("*.json"))
        if not day_files:
            continue

        if len(day_files) > args.eval_days:
            train_files = day_files[: -args.eval_days]
            eval_files = day_files[-args.eval_days :]
        else:
            train_files = day_files
            eval_files = []

        ch = ch_dir.name
        tr_rows, tr_stats = load_channel_rows(train_files, ch)
        ev_rows, ev_stats = load_channel_rows(eval_files, ch)

        if args.max_train_msgs_per_channel > 0 and len(tr_rows) > args.max_train_msgs_per_channel:
            tr_rows = tr_rows[-args.max_train_msgs_per_channel :]

        total_stats.update(tr_stats)
        total_stats.update(ev_stats)

        tr_windows = split_into_windows(tr_rows)
        ev_windows = split_into_windows(ev_rows)

        for w in tr_windows:
            rendered, pace = serialize_window(w)
            if "<|msg|>" in rendered:
                all_train_windows.append((rendered, pace))
        for w in ev_windows:
            rendered, pace = serialize_window(w)
            if "<|msg|>" in rendered:
                all_eval_windows.append((rendered, pace))

        per_channel[ch] = {
            "train_days": len(train_files),
            "eval_days": len(eval_files),
            "train_msgs": len(tr_rows),
            "eval_msgs": len(ev_rows),
            "train_windows": len(tr_windows),
            "eval_windows": len(ev_windows),
        }

    balanced_train = balance_windows(all_train_windows, args.max_hype_ratio, seed=args.seed)
    with (
        train_path.open("w", encoding="utf-8") as f_train,
        eval_path.open("w", encoding="utf-8") as f_eval,
    ):
        for rendered, pace in balanced_train:
            pace_counts[pace] += 1
            f_train.write(rendered + "\n\n")
        for rendered, _ in all_eval_windows:
            f_eval.write(rendered + "\n\n")

    summary = {
        "channels": len(per_channel),
        "totals": dict(total_stats),
        "train_pace_windows": dict(pace_counts),
        "train_bytes": train_path.stat().st_size,
        "eval_bytes": eval_path.stat().st_size,
        "per_channel": per_channel,
    }
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Channels processed : {len(per_channel)}")
    print(f"Train corpus       : {train_path} ({summary['train_bytes'] / 1e6:.2f} MB)")
    print(f"Eval corpus        : {eval_path} ({summary['eval_bytes'] / 1e6:.2f} MB)")
    print(f"Window paces       : {dict(pace_counts)}")
    print(f"Clean totals       : {dict(total_stats)}")


if __name__ == "__main__":
    main()
