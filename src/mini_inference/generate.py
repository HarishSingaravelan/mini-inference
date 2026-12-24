"""Greedy generation, without and with a KV cache. YOU WRITE generate_cached() (TODO 5)."""

import torch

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
    """Same output as generate(), in two phases: prefill, then decode.

    TODO 5. See HINTS.md.
    """
    _check(model, prompt, n_new)
    raise NotImplementedError("TODO 5: generate_cached")
