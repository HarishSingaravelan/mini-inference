"""Greedy generation, without and with a KV cache."""

import torch

from .cache import KVCache
from .model import Decoder


def _check(model: Decoder, prompt: torch.Tensor, n_new: int) -> None:
    if prompt.shape[1] < 1 or n_new < 1:
        raise ValueError("need at least one prompt token and one new token")
    if prompt.shape[1] + n_new > model.cfg.max_len:
        raise ValueError("prompt + n_new exceeds max_len")


@torch.inference_mode()
def generate(model: Decoder, prompt: torch.Tensor, n_new: int) -> torch.Tensor:
    """Baseline: re-run the whole sequence for every new token.

    prompt is (B, P). Returns (B, P + n_new).
    """
    _check(model, prompt, n_new)
    ids = prompt
    for _ in range(n_new):
        logits = model(ids)
        ids = torch.cat([ids, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return ids


@torch.inference_mode()
def generate_cached(model: Decoder, prompt: torch.Tensor, n_new: int) -> torch.Tensor:
    """Same output as generate(), in two phases: prefill, then decode."""
    _check(model, prompt, n_new)
    cache = KVCache(model.cfg, prompt.shape[0], prompt.device, model.tok_emb.weight.dtype)
    # Prefill: the whole prompt at once. Its last row predicts the first new token.
    next_id = model(prompt, cache)[:, -1].argmax(-1, keepdim=True)
    out = [prompt, next_id]
    # Decode: one token at a time. Prefill already produced one, hence n_new - 1.
    for _ in range(n_new - 1):
        next_id = model(next_id, cache)[:, -1].argmax(-1, keepdim=True)
        out.append(next_id)
    return torch.cat(out, dim=1)
