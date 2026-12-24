"""Attention on its own, with no cache."""

import torch
from torch import nn

from mini_inference.attention import MultiHeadAttention


def test_matches_pytorch(cfg):
    """Same weights in PyTorch's own layer must give the same answer."""
    torch.manual_seed(0)
    mine = MultiHeadAttention(cfg)
    ref = nn.MultiheadAttention(cfg.d_model, cfg.n_head, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(mine.qkv.weight)
        ref.in_proj_bias.copy_(mine.qkv.bias)
        ref.out_proj.weight.copy_(mine.out.weight)
        ref.out_proj.bias.copy_(mine.out.bias)
    x = torch.randn(2, 10, cfg.d_model)
    mask = nn.Transformer.generate_square_subsequent_mask(10)
    expected, _ = ref(x, x, x, attn_mask=mask, need_weights=False)
    torch.testing.assert_close(mine(x), expected, atol=1e-5, rtol=0)


def test_cannot_see_the_future(cfg):
    torch.manual_seed(0)
    attn = MultiHeadAttention(cfg)
    x = torch.randn(1, 10, cfg.d_model)
    changed = x.clone()
    changed[:, 6:] = torch.randn(1, 4, cfg.d_model)
    a, b = attn(x), attn(changed)
    torch.testing.assert_close(a[:, :6], b[:, :6], atol=1e-6, rtol=0)
    assert not torch.allclose(a[:, 6:], b[:, 6:])
