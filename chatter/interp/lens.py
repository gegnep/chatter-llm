import math
import torch
import torch.nn.functional as F

from chatter.interp.trace import ForwardTrace
from chatter.train.checkpoint import unwrap_model


def logit_lens(model, trace: ForwardTrace, pos: int, top_k: int = 8) -> list[dict]:
    if not (0 <= pos < trace.logits.shape[0]):
        raise ValueError(
            f"expected 0 <= pos < trace.logits.shape[0], got 0 <= {pos} < {trace.logits.shape[0]}"
        )
    if top_k <= 0:
        raise ValueError(f"expected top_k > 0, got {top_k}")
    raw = unwrap_model(model)
    device = raw.lm_head.weight.device
    dtype = raw.lm_head.weight.dtype
    xs = torch.stack([r[pos] for r in trace.residuals], dim=0).to(
        device=device, dtype=dtype
    )  # [L + 1, d_model]

    with torch.inference_mode():
        logits = raw.lm_head(raw.final_norm(xs)).float()  # [L + 1, V]
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * probs.clamp_min(1e-12).log2()).sum(dim=-1)  # [L + 1]
        k = min(top_k, probs.shape[-1])
        top_probs, top_ids = torch.topk(probs, k, dim=-1)  # [L + 1, k]

    package: list[dict] = []
    for idx in range(logits.shape[0]):
        package.append(
            {
                "layer": idx - 1,
                "entropy": float(entropy[idx].item()),
                "top_ids": top_ids[idx].tolist(),
                "top_probs": top_probs[idx].tolist(),
            }
        )

    return package


def layer_norms(trace: ForwardTrace, pos: int) -> dict[str, list[float]]:
    if not (0 <= pos < trace.logits.shape[0]):
        raise ValueError(
            f"expected 0 <= pos < trace.logits.shape[0], got 0 <= {pos} < {trace.logits.shape[0]}"
        )
    return {
        "residuals": [float(r[pos].norm().item()) for r in trace.residuals],
        "attn_outs": [float(a[pos].norm().item()) for a in trace.attn_outs],
        "mlp_outs": [float(m[pos].norm().item()) for m in trace.mlp_outs],
    }


def top_mlp_neurons(
    model, trace: ForwardTrace, layer_idx: int, pos: int, top_n: int = 10, top_tokens: int = 6
) -> list[dict]:
    if not (0 <= layer_idx < len(trace.mlp_acts)):
        raise ValueError(
            f"expected 0 <= layer_idx < len(mlp_acts), got 0 <= {layer_idx} < {len(trace.mlp_acts)}"
        )
    if not (0 <= pos < trace.logits.shape[0]):
        raise ValueError(
            f"expected 0 <= pos < logits.shape[0], got 0 <= {pos} < {trace.logits.shape[0]}"
        )
    if top_n <= 0:
        raise ValueError(f"expected top_n > 0, got {top_n}")
    if top_tokens <= 0:
        raise ValueError(f"expected top_tokens > 0, got {top_tokens}")

    raw = unwrap_model(model)
    acts = trace.mlp_acts[layer_idx][pos]
    n = min(top_n, acts.shape[0])
    top_idx = acts.abs().topk(n).indices

    with torch.inference_mode():
        w_down = raw.layers[layer_idx].mlp.w_down.weight  # [d_model, d_ff]
        device = w_down.device
        cols = w_down[:, top_idx.to(device)].float()  # [d_model, n]
        top_acts = acts[top_idx].to(device=device, dtype=torch.float32)  # [n]
        contrib = cols.T * top_acts[:, None]  # [n, d_model]

        rms = trace.residuals[-1][pos].to(device).pow(2).mean().add(raw.cfg.norm_eps).sqrt()
        scaled = (contrib / rms) * raw.final_norm.weight.float()  # [n, d_model]
        delta = scaled @ raw.lm_head.weight.float().T  # [n, V]

        k = min(top_tokens, delta.shape[-1])
        boost_vals, boost_ids = torch.topk(delta, k, dim=-1)  # [n, k]
        supp_vals, supp_ids = torch.topk(-delta, k, dim=-1)  # [n, k]

        package: list[dict] = []
        for i in range(n):
            package.append(
                {
                    "neuron": int(top_idx[i].item()),
                    "activation": float(top_acts[i].item()),
                    "boosted_ids": boost_ids[i].tolist(),
                    "boosted_logits": boost_vals[i].tolist(),
                    "suppressed_ids": supp_ids[i].tolist(),
                    "suppressed_logits": (-supp_vals[i]).tolist(),
                }
            )
    return package


def prompt_surprisal(trace: ForwardTrace, input_ids: torch.Tensor) -> list[dict]:
    if not (
        input_ids.ndim == 2
        and input_ids.shape[0] == 1
        and input_ids.shape[1] == trace.logits.shape[0]
    ):
        raise ValueError(f"invalid input_id ndim or shape")

    with torch.inference_mode():
        ids = input_ids[0].to(trace.logits.device)  # [T]
        all_probs = F.softmax(trace.logits.float(), dim=-1)  # [T, V]
        entropies = (-(all_probs * all_probs.clamp_min(1e-12).log2()).sum(dim=-1)).tolist()

        if ids.shape[0] > 1:
            log_probs = F.log_softmax(trace.logits[:-1].float(), dim=-1)  # [T - 1, V]
            tok_lp = log_probs.gather(-1, ids[1:, None]).squeeze(-1)  # [T - 1]
            surprisal_bits = (-tok_lp / math.log(2.0)).tolist()
            tok_probs = tok_lp.exp().tolist()
        else:
            surprisal_bits, tok_probs = [], []

    package: list[dict] = []
    for t in range(ids.shape[0]):
        package.append(
            {
                "pos": t,
                "token_id": int(ids[t].item()),
                "surprisal": None if t == 0 else surprisal_bits[t - 1],
                "prob": None if t == 0 else tok_probs[t - 1],
                "next_entropy": entropies[t],
            }
        )

    return package
