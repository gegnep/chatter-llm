import pytest
import torch

from chatter.model import ChatterLM, KVCache, ModelConfig
from chatter.train.sample import generate


def _tiny_cfg(max_seq_len: int = 32, sdpa_backend: str = "math") -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        vocab_size=128,
        max_seq_len=max_seq_len,
        sdpa_backend=sdpa_backend,
    )


def test_cache_validation_and_memory():
    assert (
        KVCache(ModelConfig.sanity(), batch_size=1, dtype=torch.bfloat16).memory_bytes()
        == 12 * 1024 * 1024
    )
    assert (
        KVCache(ModelConfig.target(), batch_size=1, dtype=torch.bfloat16).memory_bytes()
        == 48 * 1024 * 1024
    )

    cfg = _tiny_cfg()
    model = ChatterLM(cfg)
    cache = KVCache(cfg, batch_size=1, dtype=torch.bfloat16)
    k = torch.zeros(1, cfg.n_kv_heads, 2, cfg.head_dim)
    ids = torch.randint(0, cfg.vocab_size, (1, 4))
    model(ids, kv_cache=cache)
    with pytest.raises(ValueError):
        KVCache(cfg, batch_size=0, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        KVCache(cfg, batch_size=1, dtype=torch.bfloat16, max_seq_len=64)
    with pytest.raises(ValueError):
        cache.update(0, k, k, start_pos=-1)
    with pytest.raises(ValueError):
        cache.update(0, k, k, start_pos=31)
    with pytest.raises(ValueError):
        model(ids[:, :1], start_pos=0, kv_cache=cache)

    cache.reset()
    assert cache.seq_len == 0


def test_prefill_plus_decode_parity():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = ChatterLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.inference_mode():
        logits_full, _ = model(ids)
        cache = KVCache(cfg, batch_size=2, device="cpu", dtype=torch.float32)
        prefill_logits, _ = model(ids[:, :5], kv_cache=cache)
        chunks = [prefill_logits]
        for t in range(5, 12):
            step_logits, _ = model(ids[:, t : t + 1], kv_cache=cache)
            chunks.append(step_logits)
        logits_cached = torch.cat(chunks, dim=1)
    assert torch.allclose(logits_cached, logits_full, atol=1e-5, rtol=1e-5)


def test_multiturn_chunk_parity():
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = ChatterLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 12))

    with torch.inference_mode():
        logits_full, _ = model(ids)
        cache = KVCache(cfg, batch_size=2, device="cpu", dtype=torch.float32)
        chunks = []
        for s, e in [(0, 4), (4, 7), (7, 11), (11, 12)]:
            step_logits, _ = model(ids[:, s:e], kv_cache=cache)
            chunks.append(step_logits)
        logits_cached = torch.cat(chunks, dim=1)
    assert torch.allclose(logits_cached, logits_full, atol=1e-5, rtol=1e-5)


def test_generate_cached_vs_uncached_parity():
    torch.manual_seed(2)
    cfg = _tiny_cfg(max_seq_len=12)
    model = ChatterLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 8))

    cached = generate(model, prompt, max_new_tokens=8, temperature=0, use_cache=True)
    not_cached = generate(model, prompt, max_new_tokens=8, temperature=0, use_cache=False)
    assert torch.equal(cached, not_cached)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA GPU")
def test_rocm_bf16_flash_parity():
    torch.manual_seed(3)
    device = torch.device("cuda")
    cfg = _tiny_cfg(sdpa_backend="flash")
    model = ChatterLM(cfg).to(device).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 12), device=device)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits_full, _ = model(ids)
        cache = KVCache(cfg, batch_size=2, device=device, dtype=torch.bfloat16)
        prefill_logits, _ = model(ids[:, :5], kv_cache=cache)
        chunks = [prefill_logits]
        for t in range(5, 12):
            step_logits, _ = model(ids[:, t : t + 1], kv_cache=cache)
            chunks.append(step_logits)
        assert torch.allclose(torch.cat(chunks, dim=1), logits_full, atol=2e-2, rtol=2e-2)
        cache.reset()
        chunks = []
        for s, e in [(0, 4), (4, 7), (7, 12)]:
            step_logits, _ = model(ids[:, s:e], kv_cache=cache)
            chunks.append(step_logits)
        assert torch.allclose(torch.cat(chunks, dim=1), logits_full, atol=2e-2, rtol=2e-2)
