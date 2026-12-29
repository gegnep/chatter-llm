from collections import defaultdict
from collections.abc import Sequence

import contextlib
import math
import torch
import torch.nn.functional as F

from chatter.interp.trace import ForwardTrace
from chatter.train.checkpoint import unwrap_model


def inspect_attention_layer(
    model, trace: ForwardTrace, layer_idx: int, pos: int, top_tokens: int = 5
) -> dict:
    if not (0 <= layer_idx < len(trace.attn_outs)):
        raise ValueError(
            f"expected 0 <= layer_idx < len(attn_outs), got 0 <= {layer_idx} < {len(trace.attn_outs)}"
        )
    if not (0 <= pos < trace.logits.shape[0]):
        raise ValueError(
            f"expected 0 <= pos < logits.shape[0], got 0 <= {pos} < {trace.logits.shape[0]}"
        )
    if top_tokens <= 0:
        raise ValueError(f"expected top_tokens > 0, got {top_tokens}")

    raw = unwrap_model(model)
    block = raw.layers[layer_idx]
    attn = block.attn
    device = attn.w_q.weight.device
    dtype = attn.w_q.weight.dtype

    with torch.inference_mode():
        x = (
            trace.residuals[layer_idx].unsqueeze(0).to(device=device, dtype=dtype)
        )  # [1, T, d_model]
        seq_len = x.shape[1]
        h = block.attn_norm(x)

        q = attn.w_q(h).view(1, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.w_k(h).view(1, seq_len, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.w_v(h).view(1, seq_len, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        if attn.q_norm is not None and attn.k_norm is not None:
            q = attn.q_norm(q)
            k = attn.k_norm(k)

        q, k = raw.rope(q, k, start_pos=0)

        if attn.kv_groups > 1:
            k = k.repeat_interleave(attn.kv_groups, dim=1)
            v = v.repeat_interleave(attn.kv_groups, dim=1)

        q_pos = q[0, :, pos : pos + 1, :].float()  # [H_q, 1, d_h]
        k_past = k[0, :, : pos + 1, :].float()  # [H_q, pos + 1, d_h]
        scores = (q_pos @ k_past.transpose(-2, -1)) / math.sqrt(attn.head_dim)  # [H_q, 1, pos + 1]
        weights = F.softmax(scores, dim=-1).squeeze(1)  # [H_q, pos + 1]

        head_out = (weights.unsqueeze(1) @ v[0, :, : pos + 1, :].float()).squeeze(1)  # [H_q, d_h]
        w_o = attn.w_o.weight.float().view(
            attn.d_model, attn.n_heads, attn.head_dim
        )  # [d_model, H_q, d_h]
        head_contrib = torch.einsum("hd,mhd->hm", head_out, w_o)  # [H_q, d_model]

        rms = trace.residuals[-1][pos].to(device).pow(2).mean().add(raw.cfg.norm_eps).sqrt()
        scaled = (head_contrib / rms) * raw.final_norm.weight.float()  # [H_q, d_model]
        delta = scaled @ raw.lm_head.weight.float().T  # [H_q, V]

        k_tok = min(top_tokens, delta.shape[-1])
        boost_vals, boost_ids = torch.topk(delta, k_tok, dim=-1)  # [H_q, k_tok]
        supp_vals, supp_ids = torch.topk(-delta, k_tok, dim=-1)  # [H_q, k_tok]

        heads: list[dict] = []
        for h in range(attn.n_heads):
            heads.append(
                {
                    "head": h,
                    "kv_head": h // attn.kv_groups,
                    "weights": weights[h].tolist(),
                    "norm": float(head_contrib[h].norm().item()),
                    "boosted_ids": boost_ids[h].tolist(),
                    "boosted_logits": boost_vals[h].tolist(),
                    "suppressed_ids": supp_ids[h].tolist(),
                    "suppressed_logits": (-supp_vals[h]).tolist(),
                }
            )

    return {
        "layer": layer_idx,
        "kv_groups": attn.kv_groups,
        "n_heads": attn.n_heads,
        "n_kv_heads": attn.n_kv_heads,
        "heads": heads,
    }


@contextlib.contextmanager
def intervene(
    model,
    *,
    ablate_heads: Sequence[tuple[int, int]] = (),
    steer_neurons: dict[tuple[int, int], float] | None = None,
):
    raw = unwrap_model(model)
    n_layers, n_heads, head_dim, d_ff = (
        len(raw.layers),
        raw.cfg.n_heads,
        raw.cfg.head_dim,
        raw.cfg.d_ff,
    )

    heads_by_layer: dict[int, list[int]] = defaultdict(list)
    for layer, head in ablate_heads:
        if not (0 <= layer < n_layers and 0 <= head < n_heads):
            raise ValueError(f"invalid head ({layer}, {head})")
        heads_by_layer[layer].append(head)

    neurons_by_layer: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (layer, neuron), val in (steer_neurons or {}).items():
        if not (0 <= layer < n_layers and 0 <= neuron < d_ff):
            raise ValueError(f"invalid neuron ({layer}, {neuron})")
        neurons_by_layer[layer].append((neuron, float(val)))

    handles = []
    try:
        for layer, heads in heads_by_layer.items():

            def _ablate_hook(_mod, inp, hs=heads):
                y = inp[0].clone()
                for h in hs:
                    y[..., h * head_dim : (h + 1) * head_dim] = 0.0
                return (y,)

            handles.append(raw.layers[layer].attn.w_o.register_forward_pre_hook(_ablate_hook))

        for layer, items in neurons_by_layer.items():

            def _steer_hook(_mod, inp, pairs=items):
                g = inp[0].clone()
                for n_idx, val in pairs:
                    g[..., n_idx] = val
                return (g,)

            handles.append(raw.layers[layer].mlp.w_down.register_forward_pre_hook(_steer_hook))

        yield
    finally:
        for h in handles:
            h.remove()


def logit_diff(clean_logits, patched_logits, pos: int, top_k: int = 8) -> dict:
    if clean_logits.shape != patched_logits.shape:
        raise ValueError(
            f"expected logit shapes to match, got {clean_logits.shape} == {patched_logits.shape}"
        )
    if not (0 <= pos < clean_logits.shape[0]):
        raise ValueError(
            f"expected 0 <= pos <= clean_logits.shape[0], got 0 <= {pos} < {clean_logits.shape[0]}"
        )
    if top_k <= 0:
        raise ValueError(f"expected top_k > 0, got {top_k}")

    with torch.inference_mode():
        p_clean = F.softmax(clean_logits[pos].float(), dim=-1)
        p_patched = F.softmax(patched_logits[pos].float(), dim=-1)
        kl = float(
            (p_clean * (p_clean.clamp_min(1e-12).log() - p_patched.clamp_min(1e-12).log()))
            .sum()
            .item()
        )
        dp = p_patched - p_clean
        k = min(top_k, dp.shape[-1])
        gained_dp, gained_ids = torch.topk(dp, k)
        dropped_dp, dropped_ids = torch.topk(-dp, k)

    return {
        "kl_div": kl,
        "top_gained_ids": gained_ids.tolist(),
        "top_gained_dp": gained_dp.tolist(),
        "top_dropped_ids": dropped_ids.tolist(),
        "top_dropped_dp": (-dropped_dp).tolist(),
    }
