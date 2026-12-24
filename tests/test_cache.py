"""TODO 2. The cache on its own, with no model."""

import pytest
import torch

from mini_inference.cache import LayerCache


def kv(cfg, n):
    shape = (2, cfg.n_head, n, cfg.head_dim)
    return torch.randn(shape), torch.randn(shape)


def test_returns_everything_stored_so_far(cfg):
    cache = LayerCache(cfg, batch=2)
    k1, v1 = kv(cfg, 5)
    k, v = cache.update(k1, v1)
    assert cache.length == 5
    assert torch.equal(k, k1) and torch.equal(v, v1)
    k2, v2 = kv(cfg, 1)
    k, v = cache.update(k2, v2)
    assert cache.length == 6
    assert torch.equal(k, torch.cat([k1, k2], dim=2))
    assert torch.equal(v, torch.cat([v1, v2], dim=2))


def test_can_be_filled_exactly_but_not_overfilled(cfg):
    cache = LayerCache(cfg, batch=2)
    cache.update(*kv(cfg, cfg.max_len))
    assert cache.length == cfg.max_len
    with pytest.raises(ValueError):
        cache.update(*kv(cfg, 1))
