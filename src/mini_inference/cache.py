"""The KV cache. YOU WRITE LayerCache.update() (TODO 2)."""

import torch

from .config import ModelConfig


class LayerCache:
    """Keys and values already computed by ONE attention layer.

    Storage is allocated once at full size. Growing it with torch.cat would copy
    everything stored so far on every step.
    """

    def __init__(self, cfg: ModelConfig, batch: int, device=None, dtype=torch.float32):
        shape = (batch, cfg.n_head, cfg.max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0  # how many positions are filled

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store new keys/values, each (B, n_head, T_new, head_dim).

        Return ALL valid keys and values so far: (B, n_head, length, head_dim).
        Raise ValueError if the new tokens do not fit.
        """
        raise NotImplementedError("TODO 2: LayerCache.update")


class KVCache:
    """One LayerCache per transformer block."""

    def __init__(self, cfg: ModelConfig, batch: int, device=None, dtype=torch.float32):
        self.layers = [LayerCache(cfg, batch, device, dtype) for _ in range(cfg.n_layer)]

    @property
    def length(self) -> int:
        return self.layers[0].length

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for c in self.layers for t in (c.k, c.v))
