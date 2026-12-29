from dataclasses import dataclass

import torch
import torch.nn as nn

from chatter.train.checkpoint import unwrap_model


@dataclass(frozen=True)
class ForwardTrace:
    logits: torch.Tensor  # [T, vocab_size]
    residuals: list[torch.Tensor]  # [T, d_model]
    attn_outs: list[torch.Tensor]  # [T, d_model]
    mlp_outs: list[torch.Tensor]  # [T, d_model]
    mlp_acts: list[torch.Tensor]  # [T, d_ff]


def capture_trace(model: nn.Module, input_ids: torch.Tensor) -> ForwardTrace:
    raw = unwrap_model(model)
    if not (input_ids.ndim == 2 and input_ids.shape[0] == 1):
        raise ValueError(
            f"expected input_ids.ndim == 2 and .shape[0] == 1, got {input_ids.ndim}, {input_ids.shape[0]}"
        )
    was_training = raw.training
    raw.eval()
    n_layers = len(raw.layers)
    residuals: list[torch.Tensor | None] = [None] * (n_layers + 1)
    attn_outs: list[torch.Tensor | None] = [None] * n_layers
    mlp_outs: list[torch.Tensor | None] = [None] * n_layers
    mlp_acts: list[torch.Tensor | None] = [None] * n_layers
    handles = []

    try:

        def _emb_hook(_mod, _inp, out):
            residuals[0] = out[0].detach().float()

        handles.append(raw.tok_emb.register_forward_hook(_emb_hook))

        for layer_idx, block in enumerate(raw.layers):

            def _wdown_hook(_mod, inp, out, i=layer_idx):
                mlp_acts[i] = inp[0][0].detach().float()  # inp is tuple; inp[0] = [1, T, d_ff]
                mlp_outs[i] = out[0].detach().float()  # out = [1, T, d_model]

            handles.append(block.mlp.w_down.register_forward_hook(_wdown_hook))

            def _attn_hook(_mod, _inp, out, i=layer_idx):
                attn_outs[i] = out[0].detach().float()

            handles.append(block.attn.register_forward_hook(_attn_hook))

            def _block_hook(_mod, _inp, out, i=layer_idx):
                residuals[i + 1] = out[0].detach().float()

            handles.append(block.register_forward_hook(_block_hook))

        with torch.inference_mode():
            if input_ids.is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = raw(input_ids)
            else:
                logits, _ = raw(input_ids)
            logits_out = logits[0].detach().float()
        return ForwardTrace(
            logits=logits_out,
            residuals=residuals,
            attn_outs=attn_outs,
            mlp_outs=mlp_outs,
            mlp_acts=mlp_acts,
        )
    finally:
        for h in handles:
            h.remove()
        raw.train(was_training)
