"""ChatterLM X-Ray & Interpretability Lab (Catppuccin Mocha + Neuron Lens style).

Interactive inference and mechanistic interpretability workbench built on top of
ChatterLM, KVCache, and chatter.interp:
  - Turn-segmented token stream (OG prompt vs. user turns vs. model replies vs. branches)
  - Sampling Microscope with live client-side "What-If" temp / top_k / top_p sliders
  - Logit Lens + Sublayer L2 Norm profile across depth
  - Neuron Lens-inspired SwiGLU explorer ("Fires on" sequence + vocab triggers,
    "Makes the model say" direct logit attribution, global unit search across all layers)
  - GQA Attention head explorer with token-stream Spotlight and causal Zero Ablation / Steering

Usage:
    nix develop -c python scripts/xray_lab.py
    nix develop -c python scripts/xray_lab.py --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatter.interp import (
    ForwardTrace,
    capture_trace,
    inspect_attention_layer,
    intervene,
    layer_norms,
    logit_diff,
    logit_lens,
    prompt_surprisal,
    top_mlp_neurons,
)
from chatter.model import ChatterLM, KVCache, ModelConfig
from chatter.train.data import open_shard
from chatter.train.sample import _filter_top_k_top_p

HTML_PATH = Path(__file__).resolve().with_name("xray_lab.html")

PRESETS: list[dict[str, str]] = [
    {
        "id": "dinner",
        "name": "Twitch: Dinner question (1-turn)",
        "mode": "chat",
        "text": (
            "<|meta|> pace: conversational <|chat|>\n"
            "<|msg|> u1: chat what should I eat for dinner tonight <|end|>\n"
            "<|msg|> u2:"
        ),
    },
    {
        "id": "boss",
        "name": "Twitch: Boss attempt (multi-turn)",
        "mode": "chat",
        "text": (
            "<|meta|> pace: conversational <|chat|>\n"
            "<|msg|> broadcaster: alright chat one more boss attempt then I'm calling it <|end|>\n"
            "<|msg|> u1: you literally said that 45 minutes ago <|end|>\n"
            "<|msg|> u2: @u1 shh let him cook he actually got to phase 2 last try <|end|>\n"
            "<|msg|> u3:"
        ),
    },
    {
        "id": "keyboard",
        "name": "Twitch: Slow chat + <|pause|>",
        "mode": "chat",
        "text": (
            "<|meta|> pace: slow <|chat|>\n"
            "<|msg|> u1: anyone here ever built a custom keyboard? trying to pick switches <|end|>\n"
            "<|msg|> u2: @u1 yeah depends if you want linear or tactile, tactile feels way nicer for typing <|end|>\n"
            "<|pause|>\n"
            "<|msg|> u1: @u2 probably tactile then, mostly coding and gaming <|end|>\n"
            "<|msg|> u3:"
        ),
    },
    {
        "id": "throw",
        "name": "Twitch: Threw the run",
        "mode": "chat",
        "text": (
            "<|meta|> pace: fast <|chat|>\n"
            "<|msg|> u1: no way he just threw that entire run <|end|>\n"
            "<|msg|> u2:"
        ),
    },
    {
        "id": "web_games",
        "name": "Web: History of video games",
        "mode": "raw",
        "text": "The history of video games began in",
    },
]


def discover_checkpoints(checkpoints_dir: Path, runs_dir: Path) -> list[Path]:
    found: list[Path] = []
    for root in (checkpoints_dir, runs_dir):
        if root.exists():
            found.extend(sorted(root.rglob("*.pt")))
    unique: dict[Path, Path] = {}
    for p in found:
        rp = p.resolve()
        if rp not in unique:
            unique[rp] = p

    def _sort_key(p: Path) -> tuple[int, int, int, str]:
        s = str(p).lower()
        is_target = 0 if "target" in s else 1
        is_mid = 0 if "mid" in s else 1
        is_final = 0 if p.name == "final.pt" else 1
        return (is_target, is_mid, is_final, s)

    return sorted(unique.values(), key=_sort_key)


def _format_token_piece(tok: Tokenizer, tid: int) -> str:
    decoded = tok.decode([tid], skip_special_tokens=False)
    if not decoded or "\ufffd" in decoded:
        raw_tok = tok.id_to_token(tid)
        if raw_tok is not None:
            return raw_tok
    return decoded


def _depth_band(layer_idx: int, n_layers: int) -> str:
    frac = (layer_idx + 0.5) / max(n_layers, 1)
    if frac < 1.0 / 3.0:
        return "sensory"
    if frac < 2.0 / 3.0:
        return "association"
    return "motor"


def _parse_interventions(
    payload: dict[str, Any],
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], float]]:
    ablate_heads: list[tuple[int, int]] = []
    for item in payload.get("ablate_heads") or []:
        ablate_heads.append((int(item[0]), int(item[1])))
    ablate_heads = sorted(set(ablate_heads))

    steer_neurons: dict[tuple[int, int], float] = {}
    raw_steer = payload.get("steer_neurons") or []
    if isinstance(raw_steer, dict):
        for k, v in raw_steer.items():
            layer_s, neuron_s = str(k).split(":", 1)
            steer_neurons[(int(layer_s), int(neuron_s))] = float(v)
    else:
        for item in raw_steer:
            steer_neurons[(int(item["layer"]), int(item["neuron"]))] = float(item["value"])

    return ablate_heads, steer_neurons


def _intervention_sig(
    ablate_heads: list[tuple[int, int]],
    steer_neurons: dict[tuple[int, int], float],
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[tuple[int, int], float], ...]]:
    return (tuple(sorted(ablate_heads)), tuple(sorted(steer_neurons.items())))


class LabEngine:
    def __init__(
        self,
        *,
        tokenizer_path: Path,
        checkpoints_dir: Path,
        runs_dir: Path,
        val_shard_path: Path,
        initial_checkpoint: Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.tokenizer_path = tokenizer_path
        self.checkpoints_dir = checkpoints_dir
        self.runs_dir = runs_dir
        self.val_shard_path = val_shard_path
        self.device = (
            device
            if device is not None
            else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        )

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.piece_cache: dict[int, str] = {}
        self.end_id = self.tok.token_to_id("<|end|>")
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.meta_id = self.tok.token_to_id("<|meta|>")
        self.msg_id = self.tok.token_to_id("<|msg|>")

        self.val_mmap = (
            open_shard(val_shard_path, expected_vocab_size=self.tok.get_vocab_size())
            if val_shard_path.exists()
            else None
        )

        self.checkpoint_path: Path | None = None
        self.checkpoint_meta: dict[str, Any] = {}
        self.model: ChatterLM | None = None
        self.cfg: ModelConfig | None = None
        self.kv_cache: KVCache | None = None

        # Active sequence, turn segments, and KV cache state
        self.token_ids: list[int] = []
        self.token_origins: list[str] = []  # "prompt" | "user" | "gen" | "forced"
        self.segments: list[dict[str, Any]] = []  # [{kind, label, meta, start, end}]
        self.turn_counter: int = 0
        self.reply_counter: int = 0
        self.cached_ids: list[int] = []
        self.cache_sig: Any = _intervention_sig([], {})
        self.last_reply_start: int | None = None
        self.last_perf: dict[str, Any] = {}

        # Trace cache (clean + active intervened) and per-layer normed embeddings cache
        self.clean_trace_ids: tuple[int, ...] | None = None
        self.clean_trace: ForwardTrace | None = None
        self.active_trace_key: tuple[tuple[int, ...], Any] | None = None
        self.active_trace: ForwardTrace | None = None
        self._normed_emb_cache: dict[int, torch.Tensor] = {}

        candidates = discover_checkpoints(checkpoints_dir, runs_dir)
        target_ckpt = initial_checkpoint or (candidates[0] if candidates else None)
        if target_ckpt is None:
            raise FileNotFoundError(
                f"No .pt checkpoints found under {checkpoints_dir} or {runs_dir}. "
                "Pass --checkpoint path/to/final.pt"
            )
        self.load_checkpoint(target_ckpt, refresh_state=False)
        self.set_prompt(PRESETS[0]["text"], label="OG Prompt · Dinner preset")

    def piece(self, tid: int) -> str:
        val = self.piece_cache.get(tid)
        if val is None:
            val = _format_token_piece(self.tok, tid)
            self.piece_cache[tid] = val
        return val

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _cache_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.device.type == "cuda" else torch.float32

    def _invalidate_traces(self) -> None:
        self.clean_trace_ids = None
        self.clean_trace = None
        self.active_trace_key = None
        self.active_trace = None

    def _reset_kv(self) -> None:
        if self.kv_cache is not None:
            self.kv_cache.reset()
        self.cached_ids = []

    def _truncate_segments_at(self, cut: int) -> None:
        updated: list[dict[str, Any]] = []
        for seg in self.segments:
            if seg["start"] >= cut:
                continue
            updated.append({**seg, "end": min(seg["end"], cut)})
        self.segments = updated

    def _shift_segments_left(self, drop: int) -> None:
        if drop <= 0:
            return
        updated: list[dict[str, Any]] = []
        for seg in self.segments:
            if seg["end"] <= drop:
                continue
            updated.append(
                {
                    **seg,
                    "start": max(0, seg["start"] - drop),
                    "end": seg["end"] - drop,
                }
            )
        self.segments = updated

    def _forward(
        self,
        step_ids: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        assert self.model is not None
        if self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = self.model(step_ids, kv_cache=kv_cache)
        else:
            logits, _ = self.model(step_ids, kv_cache=kv_cache)
        return logits

    def _make_sampling_snapshot(self, logits_1d: torch.Tensor, top_m: int = 48) -> dict[str, Any]:
        logits_f = logits_1d.detach().float()
        probs = F.softmax(logits_f, dim=-1)
        entropy = float((-(probs * probs.clamp_min(1e-12).log2()).sum()).item())
        lse = float(torch.logsumexp(logits_f, dim=-1).item())
        k = min(top_m, logits_f.shape[-1])
        top_logits, top_ids = torch.topk(logits_f, k)
        top_raw_probs = probs.gather(-1, top_ids)
        ids_list = top_ids.tolist()
        return {
            "entropy": entropy,
            "eff_branching": float(2.0 ** min(entropy, 20.0)),
            "logsumexp": lse,
            "top_mass": float(top_raw_probs.sum().item()),
            "top_ids": ids_list,
            "top_tokens": [self.piece(tid) for tid in ids_list],
            "top_logits": top_logits.tolist(),
            "top_raw_probs": top_raw_probs.tolist(),
        }

    def _vocab_triggers_for_neurons(
        self, layer_idx: int, neuron_ids: list[int], top_k: int = 6
    ) -> list[list[dict[str, Any]]]:
        """Static weight-space 'Fires on' triggers for SwiGLU neurons via tok_emb -> mlp_norm."""
        assert self.model is not None
        if not neuron_ids:
            return []
        block = self.model.layers[layer_idx]
        device = block.mlp.w_gate.weight.device

        with torch.inference_mode():
            emb_norm = self._normed_emb_cache.get(layer_idx)
            if emb_norm is None:
                emb_w = self.model.tok_emb.weight.detach()
                emb_norm = block.mlp_norm(emb_w.unsqueeze(0)).squeeze(0).float()  # [V, d_model]
                self._normed_emb_cache[layer_idx] = emb_norm

            idx_t = torch.tensor(neuron_ids, dtype=torch.long, device=device)
            w_g = block.mlp.w_gate.weight[idx_t].float()  # [N, d_model]
            w_u = block.mlp.w_up.weight[idx_t].float()  # [N, d_model]

            # [V, N] SwiGLU firing score for every vocabulary embedding (positive firers)
            scores = F.silu(emb_norm @ w_g.T) * (emb_norm @ w_u.T)
            k = min(top_k, scores.shape[0])
            top_vals, top_ids = torch.topk(scores, k, dim=0)  # [k, N]

        out: list[list[dict[str, Any]]] = []
        for col in range(len(neuron_ids)):
            items: list[dict[str, Any]] = []
            for row in range(k):
                tid = int(top_ids[row, col].item())
                items.append(
                    {
                        "id": tid,
                        "token": self.piece(tid),
                        "score": float(top_vals[row, col].item()),
                    }
                )
            out.append(items)
        return out

    def _static_neuron_outputs(
        self, layer_idx: int, neuron_ids: list[int], top_k: int = 6
    ) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
        """Static weight-space 'Makes the model say' (+/-) for unit activation = +1."""
        assert self.model is not None
        if not neuron_ids:
            return [], []
        w_down = self.model.layers[layer_idx].mlp.w_down.weight
        device = w_down.device
        with torch.inference_mode():
            idx_t = torch.tensor(neuron_ids, dtype=torch.long, device=device)
            cols = w_down[:, idx_t].float().T  # [N, d_model]
            scaled = cols * self.model.final_norm.weight.float()
            delta = scaled @ self.model.lm_head.weight.float().T  # [N, V]
            k = min(top_k, delta.shape[-1])
            pos_v, pos_i = torch.topk(delta, k, dim=-1)
            neg_v, neg_i = torch.topk(-delta, k, dim=-1)

        boosts: list[list[dict[str, Any]]] = []
        supps: list[list[dict[str, Any]]] = []
        for row in range(len(neuron_ids)):
            boosts.append(
                [
                    {"id": tid, "token": self.piece(tid), "logit": val}
                    for tid, val in zip(pos_i[row].tolist(), pos_v[row].tolist(), strict=True)
                ]
            )
            supps.append(
                [
                    {"id": tid, "token": self.piece(tid), "logit": -val}
                    for tid, val in zip(neg_i[row].tolist(), neg_v[row].tolist(), strict=True)
                ]
            )
        return boosts, supps

    def load_checkpoint(self, path: Path, *, refresh_state: bool = True) -> dict[str, Any]:
        resolved = path if path.is_absolute() else (REPO_ROOT / path)
        if not resolved.exists():
            raise FileNotFoundError(f"Checkpoint not found: {resolved}")

        ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
        cfg_dict = dict(ckpt["model_cfg"])
        if self.device.type != "cuda" and cfg_dict.get("sdpa_backend") in ("flash", "efficient"):
            cfg_dict["sdpa_backend"] = "math"
        cfg = ModelConfig(**cfg_dict)

        self.model = None
        self.kv_cache = None
        self._normed_emb_cache.clear()
        self._invalidate_traces()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        model = ChatterLM(cfg)
        model.load_state_dict(ckpt["model"])
        model = model.to(self.device).eval()

        self.model = model
        self.cfg = cfg
        self.kv_cache = KVCache(
            cfg,
            batch_size=1,
            max_seq_len=cfg.max_seq_len,
            device=self.device,
            dtype=self._cache_dtype(),
        )
        self.checkpoint_path = resolved
        n_params = sum(p.numel() for p in model.parameters())
        self.checkpoint_meta = {
            "path": str(resolved.relative_to(REPO_ROOT))
            if resolved.is_relative_to(REPO_ROOT)
            else str(resolved),
            "step": int(ckpt.get("step", 0)),
            "tokens_seen": int(ckpt.get("tokens_seen", 0)),
            "n_params": n_params,
            "device": str(self.device),
            "device_name": (
                torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
            ),
            "cfg": asdict(cfg),
        }
        self._reset_kv()
        self.last_reply_start = None
        self.last_perf = {}
        if len(self.token_ids) > cfg.max_seq_len:
            drop = len(self.token_ids) - cfg.max_seq_len
            self.token_ids = self.token_ids[drop:]
            self.token_origins = self.token_origins[drop:]
            self._shift_segments_left(drop)
        return self.get_state() if (refresh_state and self.token_ids) else {}

    def _ensure_traces(
        self,
        ablate_heads: list[tuple[int, int]],
        steer_neurons: dict[tuple[int, int], float],
    ) -> tuple[ForwardTrace, ForwardTrace]:
        assert self.model is not None and self.cfg is not None
        ids_tuple = tuple(self.token_ids)
        if not ids_tuple:
            raise ValueError("Prompt cannot be empty")
        sig = _intervention_sig(ablate_heads, steer_neurons)
        ids_tensor = torch.tensor([self.token_ids], dtype=torch.long, device=self.device)

        if self.clean_trace_ids != ids_tuple or self.clean_trace is None:
            self.clean_trace = capture_trace(self.model, ids_tensor)
            self.clean_trace_ids = ids_tuple

        if not ablate_heads and not steer_neurons:
            self.active_trace = self.clean_trace
            self.active_trace_key = (ids_tuple, sig)
            return self.clean_trace, self.clean_trace

        if self.active_trace_key != (ids_tuple, sig) or self.active_trace is None:
            with intervene(self.model, ablate_heads=ablate_heads, steer_neurons=steer_neurons):
                self.active_trace = capture_trace(self.model, ids_tensor)
            self.active_trace_key = (ids_tuple, sig)
        return self.clean_trace, self.active_trace

    def _sync_kv_prefix(
        self,
        prefix_ids: list[int],
        sig: Any,
    ) -> tuple[int, int, float, torch.Tensor | None]:
        assert self.kv_cache is not None and self.cfg is not None
        max_len = self.cfg.max_seq_len
        if len(prefix_ids) > max_len:
            prefix_ids = prefix_ids[-max_len:]

        if self.cache_sig != sig:
            common = 0
        else:
            limit = min(len(self.cached_ids), len(prefix_ids), self.kv_cache.seq_len)
            common = 0
            while common < limit and self.cached_ids[common] == prefix_ids[common]:
                common += 1

        if common == len(prefix_ids) and common > 0:
            common -= 1

        self.kv_cache.seq_len = common
        self.cached_ids = list(prefix_ids[:common])
        self.cache_sig = sig

        to_feed = prefix_ids[common:]
        self._sync_device()
        t0 = time.perf_counter()
        step_t = torch.tensor([to_feed], dtype=torch.long, device=self.device)
        logits = self._forward(step_t, kv_cache=self.kv_cache)
        self._sync_device()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        self.cached_ids = list(prefix_ids)
        return common, len(to_feed), prefill_ms, logits[0, -1, :].float()

    def set_prompt(self, text: str, label: str = "OG Prompt") -> dict[str, Any]:
        assert self.cfg is not None
        ids = self.tok.encode(text).ids
        if not ids:
            raise ValueError("Encoded prompt is empty")
        if len(ids) > self.cfg.max_seq_len:
            ids = ids[-self.cfg.max_seq_len :]
        self.token_ids = list(ids)
        self.token_origins = ["prompt"] * len(ids)
        self.turn_counter = 0
        self.reply_counter = 0
        self.segments = [
            {
                "kind": "seed",
                "label": label,
                "meta": f"{len(ids)} tok",
                "start": 0,
                "end": len(ids),
            }
        ]
        self.last_reply_start = None
        self.last_perf = {}
        self._invalidate_traces()
        return self.get_state()

    def append_turn(
        self,
        *,
        speaker: str,
        message: str,
        add_pause: bool = False,
        next_speaker: str = "",
        pace: str = "conversational",
    ) -> dict[str, Any]:
        cur_text = (
            self.tok.decode(self.token_ids, skip_special_tokens=False) if self.token_ids else ""
        )
        parts: list[str] = []
        had_chat_header = "<|chat|>" in cur_text
        if not had_chat_header:
            parts.append(f"<|meta|> pace: {pace} <|chat|>")
        else:
            cur_text = cur_text.rstrip()
            lines = cur_text.splitlines()
            if lines and lines[-1].startswith("<|msg|>") and "<|end|>" not in lines[-1]:
                cur_text = "\n".join(lines[:-1])
            if cur_text:
                parts.append(cur_text)

        if add_pause:
            parts.append("<|pause|>")
        msg_clean = message.strip()
        if msg_clean:
            parts.append(f"<|msg|> {speaker}: {msg_clean} <|end|>")
        if next_speaker.strip():
            parts.append(f"<|msg|> {next_speaker.strip()}:")

        full_text = "\n".join(p for p in parts if p)
        assert self.cfg is not None
        new_ids = self.tok.encode(full_text).ids

        common = 0
        limit = min(len(self.token_ids), len(new_ids))
        while common < limit and self.token_ids[common] == new_ids[common]:
            common += 1

        self._truncate_segments_at(common)
        added = len(new_ids) - common
        if added > 0:
            self.turn_counter += 1
            turn_label = f"Turn {self.turn_counter} · {speaker}"
            if next_speaker.strip():
                turn_label += f" → {next_speaker.strip()}:"
            self.segments.append(
                {
                    "kind": "user_turn",
                    "label": turn_label,
                    "meta": f"+{added} tok" + (" · <|pause|>" if add_pause else ""),
                    "start": common,
                    "end": len(new_ids),
                }
            )

        new_origins = self.token_origins[:common] + ["user"] * added
        if len(new_ids) > self.cfg.max_seq_len:
            drop = len(new_ids) - self.cfg.max_seq_len
            new_ids = new_ids[drop:]
            new_origins = new_origins[drop:]
            self._shift_segments_left(drop)

        self.token_ids = list(new_ids)
        self.token_origins = new_origins
        self.last_reply_start = None
        self._invalidate_traces()
        return self.get_state()

    def sample_val_seed(self) -> dict[str, Any]:
        if self.val_mmap is None:
            preset = random.choice(PRESETS[:4])
            return {"text": preset["text"], "source": f"preset:{preset['id']}"}

        n_tok = len(self.val_mmap)
        meta_id = self.meta_id
        eot_id = self.eot_id
        msg_id = self.msg_id
        rng = random.Random()

        for _ in range(30):
            start_scan = rng.randint(0, max(0, n_tok - 4096))
            window = self.val_mmap[start_scan : start_scan + 2048].astype("int64").tolist()
            try:
                m_idx = window.index(meta_id)
            except ValueError:
                continue
            sub = window[m_idx:]
            if eot_id is not None and eot_id in sub:
                sub = sub[: sub.index(eot_id)]
            msg_positions = [i for i, t in enumerate(sub) if t == msg_id]
            if len(msg_positions) < 4:
                continue
            target_turn_idx = rng.randint(3, min(len(msg_positions) - 1, 9))
            cut_msg_pos = msg_positions[target_turn_idx]
            prefix_slice = sub[:cut_msg_pos]
            turn_tail = self.tok.decode(
                sub[cut_msg_pos : cut_msg_pos + 10], skip_special_tokens=False
            )
            colon_idx = turn_tail.find(":")
            if colon_idx == -1 or colon_idx > 24:
                continue
            speaker_prompt = turn_tail[: colon_idx + 1]
            text = (
                self.tok.decode(prefix_slice, skip_special_tokens=False).rstrip()
                + "\n"
                + speaker_prompt
            )
            if 25 <= len(self.tok.encode(text).ids) <= 260:
                return {"text": text, "source": f"val_0000.bin@{start_scan + m_idx:,}"}

        return {"text": PRESETS[1]["text"], "source": "preset:boss"}

    def _run_generation(
        self,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        use_cache: bool,
        stop_on_end: bool,
        seed: int | None,
        ablate_heads: list[tuple[int, int]],
        steer_neurons: dict[tuple[int, int], float],
        forced_first_token: int | None = None,
        segment_kind: str = "model_turn",
        segment_label: str | None = None,
    ) -> dict[str, Any]:
        assert self.model is not None and self.cfg is not None and self.kv_cache is not None
        if not self.token_ids:
            raise ValueError("Prompt cannot be empty")
        max_len = self.cfg.max_seq_len
        stop_id = self.end_id if stop_on_end else self.eot_id
        sig = _intervention_sig(ablate_heads, steer_neurons)

        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)

        reused = 0
        prefilled = 0
        prefill_ms = 0.0
        decode_tokens = 0
        decode_ms = 0.0

        seg_start = len(self.token_ids)
        self.last_reply_start = seg_start

        def _pick_next(next_logits: torch.Tensor) -> int:
            if temperature <= 0.0:
                return int(torch.argmax(next_logits).item())
            scaled = next_logits.unsqueeze(0) / temperature
            filtered = _filter_top_k_top_p(scaled, top_k, top_p)
            probs = F.softmax(filtered, dim=-1)
            return int(torch.multinomial(probs, num_samples=1, generator=gen).item())

        with torch.inference_mode(), intervene(
            self.model, ablate_heads=ablate_heads, steer_neurons=steer_neurons
        ):
            if forced_first_token is not None:
                self.token_ids.append(forced_first_token)
                self.token_origins.append("forced")
                if len(self.token_ids) > max_len:
                    drop = len(self.token_ids) - max_len
                    self.token_ids = self.token_ids[drop:]
                    self.token_origins = self.token_origins[drop:]
                    self._shift_segments_left(drop)
                    seg_start = max(0, seg_start - drop)
                    self.last_reply_start = seg_start

            if max_new_tokens > 0:
                if use_cache:
                    reused, prefilled, prefill_ms, next_logits = self._sync_kv_prefix(
                        self.token_ids, sig
                    )
                    assert next_logits is not None
                    for step in range(max_new_tokens):
                        if step > 0:
                            self._sync_device()
                            t_dec = time.perf_counter()
                            if self.kv_cache.seq_len >= max_len:
                                self.kv_cache.reset()
                                win = self.token_ids[-max_len:]
                                step_t = torch.tensor([win], dtype=torch.long, device=self.device)
                                logits = self._forward(step_t, kv_cache=self.kv_cache)
                                self.cached_ids = list(win)
                            else:
                                step_t = torch.tensor(
                                    [[self.token_ids[-1]]], dtype=torch.long, device=self.device
                                )
                                logits = self._forward(step_t, kv_cache=self.kv_cache)
                                self.cached_ids.append(self.token_ids[-1])
                            self._sync_device()
                            decode_ms += (time.perf_counter() - t_dec) * 1000.0
                            decode_tokens += 1
                            next_logits = logits[0, -1, :].float()

                        tid = _pick_next(next_logits)
                        self.token_ids.append(tid)
                        self.token_origins.append("gen")

                        if len(self.token_ids) > max_len:
                            drop = len(self.token_ids) - max_len
                            self.token_ids = self.token_ids[drop:]
                            self.token_origins = self.token_origins[drop:]
                            self._shift_segments_left(drop)
                            seg_start = max(0, seg_start - drop)
                            self.last_reply_start = seg_start
                            self._reset_kv()

                        if stop_id is not None and tid == stop_id:
                            break
                else:
                    self._reset_kv()
                    for step in range(max_new_tokens):
                        win = self.token_ids[-max_len:]
                        self._sync_device()
                        t0 = time.perf_counter()
                        step_t = torch.tensor([win], dtype=torch.long, device=self.device)
                        logits = self._forward(step_t, kv_cache=None)
                        self._sync_device()
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        if step == 0:
                            prefilled = len(win)
                            prefill_ms = dt_ms
                        else:
                            decode_ms += dt_ms
                            decode_tokens += 1

                        tid = _pick_next(logits[0, -1, :].float())
                        self.token_ids.append(tid)
                        self.token_origins.append("gen")

                        if len(self.token_ids) > max_len:
                            drop = len(self.token_ids) - max_len
                            self.token_ids = self.token_ids[drop:]
                            self.token_origins = self.token_origins[drop:]
                            self._shift_segments_left(drop)
                            seg_start = max(0, seg_start - drop)
                            self.last_reply_start = seg_start

                        if stop_id is not None and tid == stop_id:
                            break

        seg_end = len(self.token_ids)
        gen_count = seg_end - seg_start
        if gen_count > 0:
            self.reply_counter += 1
            int_tag = ""
            if ablate_heads or steer_neurons:
                int_tag = f" · {len(ablate_heads)} abl / {len(steer_neurons)} steer"
            lbl = segment_label or f"Reply {self.reply_counter}"
            meta = f"{gen_count} tok · T={temperature:.2f}{int_tag}"
            self.segments.append(
                {
                    "kind": segment_kind,
                    "label": lbl,
                    "meta": meta,
                    "start": seg_start,
                    "end": seg_end,
                }
            )

        self._invalidate_traces()
        self.last_perf = {
            "use_cache": use_cache,
            "reused_tokens": reused,
            "prefill_tokens": prefilled,
            "prefill_ms": round(prefill_ms, 2),
            "prefill_tok_s": round(prefilled / max(prefill_ms / 1000.0, 1e-6), 1)
            if prefilled > 0
            else 0.0,
            "decode_tokens": decode_tokens,
            "decode_ms": round(decode_ms, 2),
            "decode_ms_per_tok": round(decode_ms / decode_tokens, 2) if decode_tokens > 0 else 0.0,
            "decode_tok_s": round(decode_tokens / max(decode_ms / 1000.0, 1e-6), 1)
            if decode_tokens > 0
            else 0.0,
            "generated_total": gen_count,
        }
        return self.get_state(ablate_heads=ablate_heads, steer_neurons=steer_neurons)

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        ablate_heads, steer_neurons = _parse_interventions(payload)
        reroll = bool(payload.get("reroll", False))
        if reroll and self.last_reply_start is not None:
            cut = self.last_reply_start
            self.token_ids = self.token_ids[:cut]
            self.token_origins = self.token_origins[:cut]
            self._truncate_segments_at(cut)
            if self.reply_counter > 0:
                self.reply_counter -= 1
            if self.kv_cache is not None and self.kv_cache.seq_len > cut:
                self.kv_cache.seq_len = cut
                self.cached_ids = self.cached_ids[:cut]

        top_k_raw = payload.get("top_k", 50)
        top_k = None if (top_k_raw is None or int(top_k_raw) <= 0) else int(top_k_raw)
        top_p_raw = payload.get("top_p", 0.9)
        top_p = None if (top_p_raw is None or float(top_p_raw) >= 1.0) else float(top_p_raw)
        seed_raw = payload.get("seed")
        seed = None if (seed_raw is None or str(seed_raw).strip() == "") else int(seed_raw)

        return self._run_generation(
            max_new_tokens=max(0, min(int(payload.get("max_new_tokens", 40)), 256)),
            temperature=max(0.0, float(payload.get("temperature", 0.8))),
            top_k=top_k,
            top_p=top_p,
            use_cache=bool(payload.get("use_cache", True)),
            stop_on_end=bool(payload.get("stop_on_end", True)),
            seed=seed,
            ablate_heads=ablate_heads,
            steer_neurons=steer_neurons,
        )

    def branch_from(self, payload: dict[str, Any]) -> dict[str, Any]:
        pos = int(payload["pos"])
        forced_id = int(payload["forced_token_id"])
        if not (0 <= pos < len(self.token_ids)):
            raise ValueError(f"pos {pos} out of range [0, {len(self.token_ids)})")
        cut = pos + 1
        self.token_ids = self.token_ids[:cut]
        self.token_origins = self.token_origins[:cut]
        self._truncate_segments_at(cut)
        if self.kv_cache is not None and self.kv_cache.seq_len > cut:
            self.kv_cache.seq_len = cut
            self.cached_ids = self.cached_ids[:cut]

        ablate_heads, steer_neurons = _parse_interventions(payload)
        top_k_raw = payload.get("top_k", 50)
        top_k = None if (top_k_raw is None or int(top_k_raw) <= 0) else int(top_k_raw)
        top_p_raw = payload.get("top_p", 0.9)
        top_p = None if (top_p_raw is None or float(top_p_raw) >= 1.0) else float(top_p_raw)
        seed_raw = payload.get("seed")
        seed = None if (seed_raw is None or str(seed_raw).strip() == "") else int(seed_raw)

        forced_piece = self.piece(forced_id).replace("\n", "↵").strip() or repr(self.piece(forced_id))
        return self._run_generation(
            max_new_tokens=max(0, min(int(payload.get("max_new_tokens", 32)), 256)),
            temperature=max(0.0, float(payload.get("temperature", 0.8))),
            top_k=top_k,
            top_p=top_p,
            use_cache=bool(payload.get("use_cache", True)),
            stop_on_end=bool(payload.get("stop_on_end", True)),
            seed=seed,
            ablate_heads=ablate_heads,
            steer_neurons=steer_neurons,
            forced_first_token=forced_id,
            segment_kind="branch",
            segment_label=f"Branch · forced \"{forced_piece}\"",
        )

    def _kv_telemetry(self) -> dict[str, Any]:
        assert self.kv_cache is not None and self.cfg is not None
        alloc_mib = self.kv_cache.memory_bytes() / (1024**2)
        seq_len = self.kv_cache.seq_len
        max_len = self.kv_cache.max_seq_len
        active_mib = alloc_mib * (seq_len / max_len) if max_len > 0 else 0.0
        gqa_ratio = self.cfg.kv_groups
        return {
            "seq_len": seq_len,
            "max_seq_len": max_len,
            "fill_pct": round(100.0 * seq_len / max_len, 1) if max_len > 0 else 0.0,
            "allocated_mib": round(alloc_mib, 2),
            "active_mib": round(active_mib, 2),
            "gqa_ratio": gqa_ratio,
            "mha_equivalent_mib": round(alloc_mib * gqa_ratio, 2),
            "dtype": str(self.kv_cache.dtype).replace("torch.", ""),
        }

    def get_state(
        self,
        *,
        ablate_heads: list[tuple[int, int]] | None = None,
        steer_neurons: dict[tuple[int, int], float] | None = None,
    ) -> dict[str, Any]:
        ablate_heads = ablate_heads or []
        steer_neurons = steer_neurons or {}
        _, active_trace = self._ensure_traces(ablate_heads, steer_neurons)
        ids_tensor = torch.tensor([self.token_ids], dtype=torch.long, device=self.device)
        surp = prompt_surprisal(active_trace, ids_tensor)

        tokens_out: list[dict[str, Any]] = []
        for entry in surp:
            pos = entry["pos"]
            tid = entry["token_id"]
            origin = self.token_origins[pos]
            gen_entropy = (
                surp[pos - 1]["next_entropy"]
                if (pos > 0 and origin in ("gen", "forced"))
                else None
            )
            tokens_out.append(
                {
                    "pos": pos,
                    "token_id": tid,
                    "text": self.piece(tid),
                    "origin": origin,
                    "surprisal": entry["surprisal"],
                    "prob": entry["prob"],
                    "next_entropy": entry["next_entropy"],
                    "gen_entropy": gen_entropy,
                }
            )

        # Compute per-segment summary metrics (mean surprisal / entropy)
        segments_out: list[dict[str, Any]] = []
        for seg in self.segments:
            s_toks = tokens_out[seg["start"] : seg["end"]]
            if not s_toks:
                continue
            surps = [t["surprisal"] for t in s_toks if t["surprisal"] is not None]
            ents = [t["gen_entropy"] for t in s_toks if t["gen_entropy"] is not None]
            segments_out.append(
                {
                    **seg,
                    "avg_surprisal": round(sum(surps) / len(surps), 2) if surps else None,
                    "avg_entropy": round(sum(ents) / len(ents), 2) if ents else None,
                }
            )

        ckpts = [
            str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)
            for p in discover_checkpoints(self.checkpoints_dir, self.runs_dir)
        ]

        return {
            "model": self.checkpoint_meta,
            "checkpoints": ckpts,
            "presets": PRESETS,
            "has_val_shard": self.val_mmap is not None,
            "text": self.tok.decode(self.token_ids, skip_special_tokens=False),
            "tokens": tokens_out,
            "segments": segments_out,
            "can_reroll": self.last_reply_start is not None,
            "kv_cache": self._kv_telemetry(),
            "perf": self.last_perf,
        }

    def inspect(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.model is not None and self.cfg is not None
        ablate_heads, steer_neurons = _parse_interventions(payload)
        clean_trace, active_trace = self._ensure_traces(ablate_heads, steer_neurons)

        seq_len = len(self.token_ids)
        pos = max(0, min(int(payload.get("pos", seq_len - 1)), seq_len - 1))
        n_layers = self.cfg.n_layers
        req_layer = int(payload.get("layer_idx", n_layers - 1))
        all_layers_mode = req_layer == -1
        attn_layer_idx = n_layers - 1 if all_layers_mode else max(0, min(req_layer, n_layers - 1))

        sampling = self._make_sampling_snapshot(active_trace.logits[pos], top_m=48)
        sampling["actual_next_id"] = self.token_ids[pos + 1] if pos + 1 < seq_len else None
        sampling["actual_next_token"] = (
            self.piece(self.token_ids[pos + 1]) if pos + 1 < seq_len else None
        )

        # Logit Lens across all depths
        raw_lens = logit_lens(self.model, active_trace, pos=pos, top_k=6)
        lens_out = [
            {
                "layer": row["layer"],
                "label": "Emb" if row["layer"] == -1 else f"L{row['layer']}",
                "depth_band": "emb" if row["layer"] == -1 else _depth_band(row["layer"], n_layers),
                "entropy": row["entropy"],
                "top": [
                    {"id": tid, "token": self.piece(tid), "prob": prob}
                    for tid, prob in zip(row["top_ids"], row["top_probs"], strict=True)
                ],
            }
            for row in raw_lens
        ]

        norms_out = layer_norms(active_trace, pos=pos)

        # Live Neuron-Lens Atlas profile across all layers (256 neuron buckets per layer)
        atlas_layers: list[dict[str, Any]] = []
        bins = 256
        for l_idx in range(n_layers):
            acts_l = active_trace.mlp_acts[l_idx][pos].abs()  # [d_ff]
            d_ff = acts_l.shape[0]
            max_a = float(acts_l.max().item())
            top_n_idx = int(torch.argmax(acts_l).item())
            top_n_val = float(active_trace.mlp_acts[l_idx][pos, top_n_idx].item())
            stride = max(1, d_ff // bins)
            usable = (d_ff // stride) * stride
            pooled = acts_l[:usable].view(-1, stride).max(dim=1).values
            # Use 95th percentile scaling so active neurons sparkle rather than one outlier dimming all others
            p95 = float(torch.quantile(pooled, 0.95).item())
            scale = max(p95, max_a * 0.25, 1e-6)
            intensities = [int(min(100, round(v / scale * 100))) for v in pooled.tolist()[:bins]]
            atlas_layers.append(
                {
                    "layer": l_idx,
                    "depth_band": _depth_band(l_idx, n_layers),
                    "top_neuron": top_n_idx,
                    "top_act": round(top_n_val, 3),
                    "max_abs": round(max_a, 3),
                    "attn_norm": round(norms_out["attn_outs"][l_idx], 3),
                    "mlp_norm": round(norms_out["mlp_outs"][l_idx], 3),
                    "bins": intensities,
                }
            )

        # Component energy share at this token (Embedding vs Total Attn vs Total MLP)
        emb_e = norms_out["residuals"][0]
        attn_e = sum(norms_out["attn_outs"])
        mlp_e = sum(norms_out["mlp_outs"])
        tot_e = max(emb_e + attn_e + mlp_e, 1e-6)
        energy_share = {
            "mlp_pct": round(100.0 * mlp_e / tot_e, 1),
            "attn_pct": round(100.0 * attn_e / tot_e, 1),
            "emb_pct": round(100.0 * emb_e / tot_e, 1),
        }

        # SwiGLU Neurons (single layer OR global top across ALL layers!)
        neurons_out: list[dict[str, Any]] = []
        if all_layers_mode:
            # Rank top 4 neurons per layer, merge globally by |activation| * ||w_down[:, j]||
            candidates: list[tuple[float, int, dict[str, Any]]] = []
            for l_idx in range(n_layers):
                raw_n = top_mlp_neurons(
                    self.model, active_trace, layer_idx=l_idx, pos=pos, top_n=4, top_tokens=5
                )
                w_down = self.model.layers[l_idx].mlp.w_down.weight
                for n in raw_n:
                    col_norm = float(w_down[:, n["neuron"]].float().norm().item())
                    impact = abs(n["activation"]) * col_norm
                    candidates.append((impact, l_idx, n))
            candidates.sort(key=lambda x: x[0], reverse=True)
            top_global = candidates[:16]
            # Group by layer to fetch vocab triggers efficiently
            by_layer: dict[int, list[int]] = {}
            for _, l_idx, n in top_global:
                by_layer.setdefault(l_idx, []).append(n["neuron"])
            trig_map: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for l_idx, nids in by_layer.items():
                trigs = self._vocab_triggers_for_neurons(l_idx, nids, top_k=5)
                for nid, tr in zip(nids, trigs, strict=True):
                    trig_map[(l_idx, nid)] = tr

            for impact, l_idx, n in top_global:
                nid = n["neuron"]
                seq_acts = active_trace.mlp_acts[l_idx][:, nid].tolist()
                neurons_out.append(
                    {
                        "layer": l_idx,
                        "depth_band": _depth_band(l_idx, n_layers),
                        "neuron": nid,
                        "activation": n["activation"],
                        "impact": round(impact, 3),
                        "seq_acts": seq_acts,
                        "vocab_triggers": trig_map[(l_idx, nid)],
                        "boosted": [
                            {"id": tid, "token": self.piece(tid), "logit": val}
                            for tid, val in zip(n["boosted_ids"], n["boosted_logits"], strict=True)
                        ],
                        "suppressed": [
                            {"id": tid, "token": self.piece(tid), "logit": val}
                            for tid, val in zip(
                                n["suppressed_ids"], n["suppressed_logits"], strict=True
                            )
                        ],
                    }
                )
        else:
            raw_neurons = top_mlp_neurons(
                self.model, active_trace, layer_idx=attn_layer_idx, pos=pos, top_n=14, top_tokens=6
            )
            nids = [n["neuron"] for n in raw_neurons]
            trigs = self._vocab_triggers_for_neurons(attn_layer_idx, nids, top_k=5)
            w_down = self.model.layers[attn_layer_idx].mlp.w_down.weight
            for n, tr in zip(raw_neurons, trigs, strict=True):
                nid = n["neuron"]
                col_norm = float(w_down[:, nid].float().norm().item())
                seq_acts = active_trace.mlp_acts[attn_layer_idx][:, nid].tolist()
                neurons_out.append(
                    {
                        "layer": attn_layer_idx,
                        "depth_band": _depth_band(attn_layer_idx, n_layers),
                        "neuron": nid,
                        "activation": n["activation"],
                        "impact": round(abs(n["activation"]) * col_norm, 3),
                        "seq_acts": seq_acts,
                        "vocab_triggers": tr,
                        "boosted": [
                            {"id": tid, "token": self.piece(tid), "logit": val}
                            for tid, val in zip(n["boosted_ids"], n["boosted_logits"], strict=True)
                        ],
                        "suppressed": [
                            {"id": tid, "token": self.piece(tid), "logit": val}
                            for tid, val in zip(
                                n["suppressed_ids"], n["suppressed_logits"], strict=True
                            )
                        ],
                    }
                )

        # GQA Attention layer
        raw_attn = inspect_attention_layer(
            self.model, active_trace, layer_idx=attn_layer_idx, pos=pos, top_tokens=5
        )
        attn_out = {
            "layer": raw_attn["layer"],
            "depth_band": _depth_band(raw_attn["layer"], n_layers),
            "kv_groups": raw_attn["kv_groups"],
            "n_heads": raw_attn["n_heads"],
            "n_kv_heads": raw_attn["n_kv_heads"],
            "heads": [
                {
                    "head": h["head"],
                    "kv_head": h["kv_head"],
                    "weights": h["weights"],
                    "norm": h["norm"],
                    "boosted": [
                        {"id": tid, "token": self.piece(tid), "logit": val}
                        for tid, val in zip(h["boosted_ids"], h["boosted_logits"], strict=True)
                    ],
                    "suppressed": [
                        {"id": tid, "token": self.piece(tid), "logit": val}
                        for tid, val in zip(
                            h["suppressed_ids"], h["suppressed_logits"], strict=True
                        )
                    ],
                }
                for h in raw_attn["heads"]
            ],
        }

        diff_out = None
        if ablate_heads or steer_neurons:
            raw_diff = logit_diff(clean_trace.logits, active_trace.logits, pos=pos, top_k=8)
            diff_out = {
                "kl_div": raw_diff["kl_div"],
                "gained": [
                    {"id": tid, "token": self.piece(tid), "dp": dp}
                    for tid, dp in zip(
                        raw_diff["top_gained_ids"], raw_diff["top_gained_dp"], strict=True
                    )
                ],
                "dropped": [
                    {"id": tid, "token": self.piece(tid), "dp": dp}
                    for tid, dp in zip(
                        raw_diff["top_dropped_ids"], raw_diff["top_dropped_dp"], strict=True
                    )
                ],
            }

        return {
            "pos": pos,
            "layer_idx": req_layer,
            "attn_layer_idx": attn_layer_idx,
            "token_id": self.token_ids[pos],
            "token_text": self.piece(self.token_ids[pos]),
            "sampling": sampling,
            "logit_lens": lens_out,
            "layer_norms": norms_out,
            "atlas_layers": atlas_layers,
            "energy_share": energy_share,
            "mlp_neurons": neurons_out,
            "attention": attn_out,
            "causal_diff": diff_out,
        }

    def inspect_unit(self, layer_idx: int, neuron_idx: int, pos: int, trace: ForwardTrace) -> dict[str, Any]:
        """Build a full Neuron-Lens card for one specific (layer, neuron) coordinate."""
        assert self.model is not None and self.cfg is not None
        n_layers = self.cfg.n_layers
        if not (0 <= layer_idx < n_layers and 0 <= neuron_idx < self.cfg.d_ff):
            raise ValueError(f"Invalid unit L{layer_idx}n{neuron_idx}")
        seq_acts = trace.mlp_acts[layer_idx][:, neuron_idx].tolist()
        trigs = self._vocab_triggers_for_neurons(layer_idx, [neuron_idx], top_k=6)[0]
        boosts, supps = self._static_neuron_outputs(layer_idx, [neuron_idx], top_k=6)
        w_down = self.model.layers[layer_idx].mlp.w_down.weight
        col_norm = float(w_down[:, neuron_idx].float().norm().item())
        return {
            "layer": layer_idx,
            "depth_band": _depth_band(layer_idx, n_layers),
            "neuron": neuron_idx,
            "match_score": round(float(seq_acts[pos]), 3),
            "activation": float(seq_acts[pos]),
            "impact": round(abs(float(seq_acts[pos])) * col_norm, 3),
            "seq_acts": seq_acts,
            "vocab_triggers": trigs,
            "boosted": boosts[0],
            "suppressed": supps[0],
        }

    def search_units(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Neuron-Lens global search across ALL L * d_ff SwiGLU neurons (word, L8n344 ID, or L8)."""
        assert self.model is not None and self.cfg is not None
        query = str(payload.get("query", "")).strip()
        if not query:
            raise ValueError("Search query cannot be empty")
        mode = str(payload.get("mode", "says"))  # "says" | "fires" | "random"
        top_n = max(1, min(int(payload.get("top_n", 16)), 32))
        ablate_heads, steer_neurons = _parse_interventions(payload)
        _, active_trace = self._ensure_traces(ablate_heads, steer_neurons)
        pos = max(0, min(int(payload.get("pos", len(self.token_ids) - 1)), len(self.token_ids) - 1))
        n_layers = self.cfg.n_layers

        # Support direct unit ID syntax ("L9n1383", "L9 N1383", "L9:1383") or random unit
        if mode == "random":
            l_rand = random.randrange(n_layers)
            n_rand = random.randrange(self.cfg.d_ff)
            unit = self.inspect_unit(l_rand, n_rand, pos, active_trace)
            return {
                "query": f"L{l_rand}n{n_rand}",
                "mode": "unit",
                "resolved_tokens": [],
                "total_neurons_scanned": n_layers * self.cfg.d_ff,
                "units": [unit],
            }

        m_unit = re.fullmatch(r"[lL](\d+)\s*[nN:·.\s]\s*(\d+)", query)
        if m_unit:
            l_id, n_id = int(m_unit.group(1)), int(m_unit.group(2))
            unit = self.inspect_unit(l_id, n_id, pos, active_trace)
            return {
                "query": f"L{l_id}n{n_id}",
                "mode": "unit",
                "resolved_tokens": [],
                "total_neurons_scanned": 1,
                "units": [unit],
            }

        m_layer = re.fullmatch(r"[lL](\d+)", query)
        if m_layer:
            l_id = int(m_layer.group(1))
            if not (0 <= l_id < n_layers):
                raise ValueError(f"Layer {l_id} out of range 0..{n_layers - 1}")
            raw_n = top_mlp_neurons(
                self.model, active_trace, layer_idx=l_id, pos=pos, top_n=top_n, top_tokens=6
            )
            nids = [n["neuron"] for n in raw_n]
            trigs = self._vocab_triggers_for_neurons(l_id, nids, top_k=6)
            w_down = self.model.layers[l_id].mlp.w_down.weight
            units = []
            for n, tr in zip(raw_n, trigs, strict=True):
                nid = n["neuron"]
                col_norm = float(w_down[:, nid].float().norm().item())
                units.append(
                    {
                        "layer": l_id,
                        "depth_band": _depth_band(l_id, n_layers),
                        "neuron": nid,
                        "match_score": round(n["activation"], 3),
                        "activation": n["activation"],
                        "impact": round(abs(n["activation"]) * col_norm, 3),
                        "seq_acts": active_trace.mlp_acts[l_id][:, nid].tolist(),
                        "vocab_triggers": tr,
                        "boosted": [
                            {"id": tid, "token": self.piece(tid), "logit": val}
                            for tid, val in zip(n["boosted_ids"], n["boosted_logits"], strict=True)
                        ],
                        "suppressed": [
                            {"id": tid, "token": self.piece(tid), "logit": val}
                            for tid, val in zip(
                                n["suppressed_ids"], n["suppressed_logits"], strict=True
                            )
                        ],
                    }
                )
            return {
                "query": f"L{l_id}",
                "mode": "layer",
                "resolved_tokens": [],
                "total_neurons_scanned": self.cfg.d_ff,
                "units": units,
            }

        # Word / emote token search across all layers (positive writers/firers ranked first!)
        resolved_ids: list[int] = []
        exact_id = self.tok.token_to_id(query)
        if exact_id is not None:
            resolved_ids.append(exact_id)
        else:
            for variant in (query, " " + query):
                enc = self.tok.encode(variant).ids
                if len(enc) == 1 and enc[0] not in resolved_ids:
                    resolved_ids.append(enc[0])
            if not resolved_ids:
                enc = self.tok.encode(query).ids
                if enc:
                    resolved_ids.append(enc[0])
        if not resolved_ids:
            raise ValueError(f"Could not tokenize query {query!r}")

        device = self.model.lm_head.weight.device
        id_t = torch.tensor(resolved_ids, dtype=torch.long, device=device)

        ranked: list[tuple[float, float, int, int]] = []
        with torch.inference_mode():
            if mode == "fires":
                e_vec = self.model.tok_emb.weight[id_t].mean(dim=0, keepdim=True)
                for l_idx, block in enumerate(self.model.layers):
                    h = block.mlp_norm(e_vec).float()
                    g = F.silu(h @ block.mlp.w_gate.weight.float().T) * (
                        h @ block.mlp.w_up.weight.float().T
                    )
                    scores = g.squeeze(0)
                    k = min(top_n, scores.shape[0])
                    top_vals, top_idx = torch.topk(scores, k)
                    for val, nid in zip(top_vals.tolist(), top_idx.tolist(), strict=True):
                        ranked.append((val, val, l_idx, nid))
            else:
                u_vec = (
                    self.model.lm_head.weight[id_t].mean(dim=0).float()
                    * self.model.final_norm.weight.float()
                )
                for l_idx, block in enumerate(self.model.layers):
                    scores = u_vec @ block.mlp.w_down.weight.float()
                    k = min(top_n, scores.shape[0])
                    top_vals, top_idx = torch.topk(scores, k)
                    for val, nid in zip(top_vals.tolist(), top_idx.tolist(), strict=True):
                        ranked.append((val, val, l_idx, nid))

        ranked.sort(key=lambda x: x[0], reverse=True)
        picked = ranked[:top_n]

        by_layer: dict[int, list[int]] = {}
        for _, _, l_idx, nid in picked:
            by_layer.setdefault(l_idx, []).append(nid)

        trig_map: dict[tuple[int, int], list[dict[str, Any]]] = {}
        boost_map: dict[tuple[int, int], list[dict[str, Any]]] = {}
        supp_map: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for l_idx, nids in by_layer.items():
            trigs = self._vocab_triggers_for_neurons(l_idx, nids, top_k=5)
            boosts, supps = self._static_neuron_outputs(l_idx, nids, top_k=5)
            for nid, tr, bo, su in zip(nids, trigs, boosts, supps, strict=True):
                trig_map[(l_idx, nid)] = tr
                boost_map[(l_idx, nid)] = bo
                supp_map[(l_idx, nid)] = su

        units = []
        for _, signed_score, l_idx, nid in picked:
            seq_acts = active_trace.mlp_acts[l_idx][:, nid].tolist()
            units.append(
                {
                    "layer": l_idx,
                    "depth_band": _depth_band(l_idx, n_layers),
                    "neuron": nid,
                    "match_score": round(signed_score, 3),
                    "activation": float(seq_acts[pos]),
                    "seq_acts": seq_acts,
                    "vocab_triggers": trig_map[(l_idx, nid)],
                    "boosted": boost_map[(l_idx, nid)],
                    "suppressed": supp_map[(l_idx, nid)],
                }
            )

        return {
            "query": query,
            "mode": mode,
            "resolved_tokens": [{"id": tid, "token": self.piece(tid)} for tid in resolved_ids],
            "total_neurons_scanned": n_layers * self.cfg.d_ff,
            "units": units,
        }


def make_handler(engine: LabEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path in ("/", "/index.html"):
                    html = HTML_PATH.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if path == "/api/state":
                    with engine.lock:
                        self._send_json(engine.get_state())
                    return
                if path == "/api/seed/val":
                    with engine.lock:
                        self._send_json(engine.sample_val_seed())
                    return
                self._send_json({"error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, FileNotFoundError, RuntimeError, OSError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
                with engine.lock:
                    if path == "/api/load_checkpoint":
                        self._send_json(engine.load_checkpoint(Path(payload["path"])))
                    elif path == "/api/set_prompt":
                        self._send_json(
                            engine.set_prompt(
                                str(payload["text"]),
                                label=str(payload.get("label", "OG Prompt")),
                            )
                        )
                    elif path == "/api/append_turn":
                        self._send_json(
                            engine.append_turn(
                                speaker=str(payload.get("speaker", "u1")),
                                message=str(payload.get("message", "")),
                                add_pause=bool(payload.get("add_pause", False)),
                                next_speaker=str(payload.get("next_speaker", "u2")),
                                pace=str(payload.get("pace", "conversational")),
                            )
                        )
                    elif path == "/api/generate":
                        self._send_json(engine.generate(payload))
                    elif path == "/api/branch":
                        self._send_json(engine.branch_from(payload))
                    elif path == "/api/inspect":
                        self._send_json(engine.inspect(payload))
                    elif path == "/api/search_units":
                        self._send_json(engine.search_units(payload))
                    elif path == "/api/state":
                        ablate_heads, steer_neurons = _parse_interventions(payload)
                        self._send_json(
                            engine.get_state(
                                ablate_heads=ablate_heads, steer_neurons=steer_neurons
                            )
                        )
                    else:
                        self._send_json(
                            {"error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND
                        )
            except (ValueError, KeyError, FileNotFoundError, RuntimeError, OSError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return Handler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ChatterLM X-Ray & Interpretability Lab")
    p.add_argument("--checkpoint", type=Path, default=None, help="Initial .pt checkpoint path")
    p.add_argument("--checkpoints-dir", type=Path, default=REPO_ROOT / "checkpoints")
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--tokenizer", type=Path, default=REPO_ROOT / "artifacts/chatter_bpe_32k.json")
    p.add_argument(
        "--val-shard", type=Path, default=REPO_ROOT / "data/shards/twitch/val_0000.bin"
    )
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--cpu", action="store_true", help="Force CPU execution")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu") if args.cpu else None
    engine = LabEngine(
        tokenizer_path=args.tokenizer,
        checkpoints_dir=args.checkpoints_dir,
        runs_dir=args.runs_dir,
        val_shard_path=args.val_shard,
        initial_checkpoint=args.checkpoint,
        device=device,
    )
    meta = engine.checkpoint_meta
    print(
        f"[X-Ray Lab] Loaded {meta['path']} "
        f"({meta['n_params']:,} params, step {meta['step']:,}, "
        f"{meta['tokens_seen'] / 1e9:.2f}B tok) on {meta['device_name']}"
    )
    print(f"[X-Ray Lab] Open http://{args.host}:{args.port}  (Ctrl+C to stop)")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[X-Ray Lab] Shutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
