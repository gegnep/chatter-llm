from importlib.resources import path
import math
import torch
import torch.nn.functional as F

from chatter.interp import (
    capture_trace,
    inspect_attention_layer,
    intervene,
    layer_norms,
    logit_diff,
    logit_lens,
    prompt_surprisal,
    top_mlp_neurons,
)
from chatter.model import ChatterLM, ModelConfig


def _tiny_model() -> tuple[ModelConfig, ChatterLM]:
    torch.manual_seed(0)
    cfg = ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        vocab_size=128,
        max_seq_len=32,
        sdpa_backend="math",
    )
    return cfg, ChatterLM(cfg).eval()


def test_trace_logit_lens_and_surprisal():
    cfg, model = _tiny_model()
    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    trace = capture_trace(model, ids)

    assert len(trace.residuals) == cfg.n_layers + 1
    lens = logit_lens(model, trace, pos=5, top_k=4)
    exp_prob, exp_id = F.softmax(trace.logits[5], dim=-1).topk(1)
    assert lens[-1]["top_ids"][0] == int(exp_id.item())
    assert math.isclose(lens[-1]["top_probs"][0], float(exp_prob.item()), rel_tol=1e-4)

    norms = layer_norms(trace, pos=5)
    assert len(norms["residuals"]) == cfg.n_layers + 1
    assert len(norms["attn_outs"]) == cfg.n_layers
    assert len(norms["mlp_outs"]) == cfg.n_layers

    surp = prompt_surprisal(trace, ids)
    assert surp[0]["surprisal"] is None
    mean_nats = sum(s["surprisal"] for s in surp[1:]) / (len(surp) - 1) * math.log(2.0)
    ce = F.cross_entropy(trace.logits[:-1], ids[0, 1:]).item()
    assert math.isclose(mean_nats, ce, rel_tol=1e-4)


def test_top_mlp_neurons_and_attention_weights():
    cfg, model = _tiny_model()
    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    trace = capture_trace(model, ids)

    neurons = top_mlp_neurons(model, trace, layer_idx=0, pos=5, top_n=6, top_tokens=4)
    assert len(neurons) == 6
    mags = [abs(n["activation"]) for n in neurons]
    assert mags == sorted(mags, reverse=True)

    attn = inspect_attention_layer(model, trace, layer_idx=0, pos=5, top_tokens=4)
    assert attn["n_heads"] == cfg.n_heads
    for h, entry in enumerate(attn["heads"]):
        assert entry["kv_head"] == h // cfg.kv_groups
        assert len(entry["weights"]) == 6
        assert math.isclose(sum(entry["weights"]), 1.0, abs_tol=1e-5)


def test_intervene_and_hook_cleanup():
    cfg, model = _tiny_model()
    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    clean = capture_trace(model, ids)

    with intervene(model, ablate_heads=[(0, 1)], steer_neurons={(1, 3): 10.0}):
        patched = capture_trace(model, ids)

    assert math.isclose(float(patched.mlp_acts[1][5, 3].item()), 10.0, abs_tol=1e-5)
    diff = logit_diff(clean.logits, patched.logits, pos=5, top_k=4)
    assert diff["kl_div"] > 0.0
    after = capture_trace(model, ids)
    assert torch.allclose(after.logits, clean.logits, atol=1e-6)
