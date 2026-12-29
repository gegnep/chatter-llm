import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from chatter.train.checkpoint import unwrap_model
from chatter.model.cache import KVCache


def _filter_top_k_top_p(
    logits: torch.Tensor, top_k: int | None, top_p: float | None
) -> torch.Tensor:
    # Logits: fp32, [B, V]
    if top_k is not None and top_k < logits.shape[-1]:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]  # [B, 1]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        mask = torch.zeros_like(remove).scatter_(1, sorted_idx, remove)
        logits = logits.masked_fill(mask, float("-inf"))

    return logits


def generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.9,
    stop_token_id: int | None = None,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError(
            f"expected input_ids ndim == 2 and shape[1] > 0, got {input_ids.ndim}, {tuple(input_ids.shape)}"
        )
    if max_new_tokens < 0:
        raise ValueError(f"expected max_new_tokens >= 0, got {max_new_tokens}")
    if not (math.isfinite(temperature) and temperature >= 0):
        raise ValueError(f"expected finite temp >= 0, got {temperature}")
    if not (top_k is None or top_k > 0):
        raise ValueError(f"expected top_k > 0, or none, got {top_k}")
    if not (top_p is None or 0.0 < top_p <= 1.0):
        raise ValueError(f"expected 0.0 < top_p <= 1.0, or none, got {top_p}")
    if max_new_tokens == 0:
        return input_ids.clone()

    raw = unwrap_model(model)
    max_seq_len = raw.cfg.max_seq_len
    was_training = raw.training
    raw.eval()
    ids = input_ids.clone()
    finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)

    try:
        with torch.inference_mode():
            if use_cache:
                cache_dtype = torch.bfloat16 if ids.is_cuda else next(raw.parameters()).dtype
                cache = KVCache(
                    cfg=raw.cfg,
                    batch_size=ids.shape[0],
                    max_seq_len=max_seq_len,
                    device=ids.device,
                    dtype=cache_dtype,
                )
            else:
                cache = None
            for step in range(max_new_tokens):
                if cache is None:
                    step_ids = ids[:, -max_seq_len:]
                elif step == 0:  # Prefill
                    step_ids = ids[:, -max_seq_len:]
                elif cache.seq_len >= max_seq_len:  # Cache Full!
                    cache.reset()
                    step_ids = ids[:, -max_seq_len:]
                else:  # Fast Decode!
                    step_ids = ids[:, -1:]  # [B, 1] newest token

                if ids.is_cuda:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, _ = raw(step_ids, kv_cache=cache)
                else:
                    logits, _ = raw(step_ids, kv_cache=cache)
                next_logits = logits[:, -1, :].float()

                if temperature == 0:
                    next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    probs = F.softmax(
                        _filter_top_k_top_p(next_logits / temperature, top_k, top_p), dim=-1
                    )
                    next_id = torch.multinomial(probs, num_samples=1, generator=generator)

                if stop_token_id is not None:
                    next_id = torch.where(
                        finished.unsqueeze(1), torch.full_like(next_id, stop_token_id), next_id
                    )
                    finished |= next_id.squeeze(1) == stop_token_id

                ids = torch.cat([ids, next_id], dim=1)
                if stop_token_id is not None and finished.all():
                    break
    finally:
        raw.train(was_training)
    return ids
