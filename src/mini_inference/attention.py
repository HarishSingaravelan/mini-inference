"""Multi-head masked self-attention, with an optional KV cache."""

import torch
from torch import nn

from .cache import LayerCache
from .config import ModelConfig


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        # One layer that produces Q, K and V side by side, in that order.
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> torch.Tensor:
        """x is (B, T, d_model). Returns the same shape.

        With a cache, x holds only the T new tokens. They still attend to all P
        past tokens, whose keys and values come from the cache.
        """
        B, T, C = x.shape
        # (B, T, C) -> (B, heads, T, head_dim) for each of Q, K and V.
        q, k, v = (
            t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            for t in self.qkv(x).chunk(3, dim=-1)
        )

        past = 0
        if cache is not None:
            past = cache.length  # read this before update() moves it
            k, v = cache.update(k, v)  # now P + T keys and values

        scores = q @ k.transpose(-2, -1) / self.head_dim**0.5  # (B, heads, T, P + T)
        # New token i sits at position P + i, so it may see columns 0 .. P + i.
        hidden = torch.ones(T, past + T, dtype=torch.bool, device=x.device).triu(past + 1)
        weights = scores.masked_fill(hidden, float("-inf")).softmax(dim=-1)
        return self.out((weights @ v).transpose(1, 2).reshape(B, T, C))
