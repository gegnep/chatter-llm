from dataclasses import replace

import pytest
import torch

from chatter.model import ChatterLM, ModelConfig
from chatter.train.sample import _filter_top_k_top_p, generate


def _make_cfg(**overrides) -> ModelConfig:
    base = ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        vocab_size=64,
        max_seq_len=16,
        sdpa_backend="math",
    )
    return replace(base, **overrides)


def test_generate_validation_and_training_mode() -> None:
    cfg = _make_cfg()
    model = ChatterLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (2, 4))

    with pytest.raises(ValueError):
        generate(model=model, input_ids=torch.zeros(2), max_new_tokens=64)
    with pytest.raises(ValueError):
        generate(model=model, input_ids=torch.zeros(2, 0), max_new_tokens=64)
    with pytest.raises(ValueError):
        generate(model=model, input_ids=prompt, max_new_tokens=-1)
    with pytest.raises(ValueError):
        generate(model=model, input_ids=prompt, max_new_tokens=64, temperature=-0.1)
    with pytest.raises(ValueError):
        generate(model=model, input_ids=prompt, max_new_tokens=64, top_k=0)
    with pytest.raises(ValueError):
        generate(model=model, input_ids=prompt, max_new_tokens=64, top_p=1.5)
    with pytest.raises(ValueError):
        generate(model=model, input_ids=prompt, max_new_tokens=64, top_p=0.0)

    out0 = generate(model, prompt, max_new_tokens=0)
    assert torch.equal(out0, prompt)
    assert out0 is not prompt

    model.train(True)
    out = generate(model, prompt, max_new_tokens=5)
    assert out.shape == (2, 9)
    assert model.training is True

    long_prompt = torch.randint(0, cfg.vocab_size, (1, 24))
    out_long = generate(model, long_prompt, max_new_tokens=5)
    assert out_long.shape == (1, 29)
    assert torch.equal(out_long[:, :24], long_prompt)


def test_greedy_topk_topp_and_seed() -> None:
    torch.manual_seed(0)
    cfg = _make_cfg()
    model = ChatterLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (2, 5))

    g1 = generate(model=model, input_ids=prompt, max_new_tokens=8, temperature=0.0)
    g2 = generate(model=model, input_ids=prompt, max_new_tokens=8, temperature=0.0)
    assert torch.equal(g1, g2)

    topk1 = generate(model, prompt, max_new_tokens=8, temperature=1.0, top_k=1, top_p=None)
    assert torch.equal(topk1, g1)

    gen_a = torch.Generator().manual_seed(123)
    gen_b = torch.Generator().manual_seed(123)
    s1 = generate(
        model, prompt, max_new_tokens=8, temperature=0.9, top_k=10, top_p=0.9, generator=gen_a
    )
    s2 = generate(
        model, prompt, max_new_tokens=8, temperature=0.9, top_k=10, top_p=0.9, generator=gen_b
    )
    assert torch.equal(s1, s2)

    logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    filtered = _filter_top_k_top_p(logits, top_k=None, top_p=0.1)
    assert torch.isfinite(filtered[0, 0])
    assert torch.isneginf(filtered[0, 1:]).all()
    assert torch.isfinite(torch.softmax(filtered, dim=-1)).all()


def test_stop_token_and_gpu_smoke() -> None:
    torch.manual_seed(0)
    cfg = _make_cfg()
    model = ChatterLM(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (2, 4))

    probe = generate(model, prompt[:1], max_new_tokens=1, temperature=0.0)
    stop_tok = int(probe[0, -1].item())

    out1 = generate(model, prompt[:1], max_new_tokens=8, temperature=0.0, stop_token_id=stop_tok)
    assert out1.shape == (1, 5)
    assert out1[0, -1].item() == stop_tok

    out2 = generate(model, prompt, max_new_tokens=4, temperature=0.0, stop_token_id=stop_tok)
    assert (out2[0, 4:] == stop_tok).all()

    if torch.cuda.is_available():
        gpu_cfg = _make_cfg(sdpa_backend="flash")
        gpu_model = ChatterLM(gpu_cfg).to("cuda")
        gpu_prompt = torch.randint(0, gpu_cfg.vocab_size, (2, 4), device="cuda")
        gpu_out = generate(gpu_model, gpu_prompt, max_new_tokens=6)
        assert gpu_out.is_cuda
        assert gpu_out.shape == (2, 10)
        assert ((gpu_out >= 0) & (gpu_out < gpu_cfg.vocab_size)).all()
