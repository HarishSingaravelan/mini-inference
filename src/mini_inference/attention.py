"""Multi-head masked self-attention. YOU WRITE forward() (TODO 1, then TODO 3)."""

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

        TODO 1: write this ignoring `cache`. test_attention.py should then pass.
        TODO 3: use `cache`. T is then only the NEW tokens, but they must attend
                to every past token too. See HINTS.md.
        """
        raise NotImplementedError("TODO 1: multi-head attention")
