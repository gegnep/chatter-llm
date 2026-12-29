from dataclasses import FrozenInstanceError, replace

import pytest

from chatter.model.config import ModelConfig


def test_presets():
    sanity = ModelConfig.sanity()
    assert sanity.head_dim == 64
    assert sanity.kv_groups == 3
    assert sanity.rope_theta == 10_000.0
    assert sanity.estimate_params() == 100_684_032

    target = ModelConfig.target()
    assert target.head_dim == 64
    assert target.kv_groups == 5
    assert target.max_seq_len == 2048
    assert target.rope_theta == 100_000.0
    assert target.estimate_params() == 466_682_112


def test_frozen():
    cfg = ModelConfig.sanity()
    with pytest.raises(FrozenInstanceError):
        cfg.n_layers = 99


def test_invalid_config():
    base = ModelConfig.sanity()

    with pytest.raises(ValueError):
        replace(base, n_heads=0)

    with pytest.raises(ValueError):
        replace(base, d_model=770)

    with pytest.raises(ValueError):
        replace(base, n_kv_heads=5)

    with pytest.raises(ValueError):
        replace(base, n_kv_heads=24)

    with pytest.raises(ValueError):
        ModelConfig(d_model=12, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=32)

    with pytest.raises(ValueError):
        replace(base, norm_eps=-1)

    with pytest.raises(ValueError):
        replace(base, sdpa_backend="bogus")


def test_param_deltas():
    base = ModelConfig.sanity()
    untied = replace(base, tie_embeddings=False)
    assert untied.estimate_params() - base.estimate_params() == base.vocab_size * base.d_model

    no_qk_norm = replace(base, qk_norm=False)
    assert (
        base.estimate_params() - no_qk_norm.estimate_params() == base.n_layers * 2 * base.head_dim
    )
